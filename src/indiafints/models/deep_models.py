"""Deep sequence models (LSTM, PatchTST, iTransformer) implemented in PyTorch."""

from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from indiafints.models.base import VolatilityModel

# Optimize CPU intra-op thread count for high-core laptops
if torch.get_num_threads() < 8:
    torch.set_num_threads(8)


class SequenceDataset(Dataset):
    """Dataset extracting rolling lookback windows [t - L + 1, ..., t] for origin t."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None, lookback: int = 30) -> None:
        self.lookback = lookback
        self.X = torch.tensor(X, dtype=torch.float32)
        if y is not None:
            self.y = torch.tensor(y, dtype=torch.float32)
        else:
            self.y = None

        self.valid_len = len(self.X) - self.lookback + 1
        if self.valid_len <= 0:
            raise ValueError(
                f"Data length {len(self.X)} is shorter than lookback window {self.lookback}"
            )

    def __len__(self) -> int:
        return self.valid_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        # Window ending at idx + self.lookback - 1
        start_idx = idx
        end_idx = idx + self.lookback
        x_window = self.X[start_idx:end_idx]  # Shape: (lookback, num_features)

        if self.y is not None:
            # Target at origin t = end_idx - 1
            y_target = self.y[end_idx - 1]
            return x_window, y_target
        return x_window


class LSTMVolatilityNet(nn.Module):
    """LSTM recurrent network for volatility forecasting."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, lookback, input_dim)
        _, (h_n, _) = self.lstm(x)
        # Use top layer final hidden state
        out = self.head(h_n[-1])
        return out.squeeze(-1)


class PatchTSTVolatilityNet(nn.Module):
    """PatchTST: Channel-independent patch-based Transformer encoder."""

    def __init__(
        self,
        input_dim: int,
        lookback: int = 30,
        patch_len: int = 6,
        stride: int = 3,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.lookback = lookback
        self.patch_len = patch_len
        self.stride = stride

        # Calculate number of patches
        self.num_patches = (lookback - patch_len) // stride + 1

        # Patch projection
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output head combines all channels and patches
        self.head = nn.Sequential(
            nn.Linear(input_dim * self.num_patches * d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, lookback, input_dim)
        batch_size = x.size(0)

        # Unfold into patches for each channel
        # Transpose to (batch_size, input_dim, lookback)
        x_trans = x.transpose(1, 2)
        # Unfold: (batch_size, input_dim, num_patches, patch_len)
        patches = x_trans.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # Channel independence: reshape to (batch_size * input_dim, num_patches, patch_len)
        patches = patches.contiguous().view(
            batch_size * self.input_dim, self.num_patches, self.patch_len
        )
        embed = self.patch_proj(patches) + self.pos_embed

        encoded = self.transformer(embed)
        # Reshape back to (batch_size, input_dim * num_patches * d_model)
        flattened = encoded.contiguous().view(batch_size, -1)
        out = self.head(flattened)
        return out.squeeze(-1)


class iTransformerVolatilityNet(nn.Module):
    """iTransformer: Inverted Transformer applying self-attention across variate tokens."""

    def __init__(
        self,
        input_dim: int,
        lookback: int = 30,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.lookback = lookback

        # Each variable's temporal history is embedded into a d_model variate token
        self.variate_embed = nn.Linear(lookback, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Aggregation across variate tokens
        self.head = nn.Sequential(
            nn.Linear(input_dim * d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, lookback, input_dim)
        # Transpose to (batch_size, input_dim, lookback) -> input_dim tokens of length lookback
        x_variates = x.transpose(1, 2)
        variate_tokens = self.variate_embed(x_variates)  # (batch_size, input_dim, d_model)

        # Attention across variate tokens
        encoded = self.transformer(variate_tokens)  # (batch_size, input_dim, d_model)
        flattened = encoded.contiguous().view(x.size(0), -1)
        out = self.head(flattened)
        return out.squeeze(-1)


def is_cuda_executable() -> bool:
    """Check if CUDA is both available and actually executable on this hardware architecture."""
    if not torch.cuda.is_available():
        return False
    try:
        _ = torch.zeros(1, device="cuda") + 1
        return True
    except Exception:
        return False


class DeepVolatilityModel(VolatilityModel):
    """PyTorch wrapper integrating LSTM, PatchTST, and iTransformer with device auto-detection."""

    def __init__(
        self,
        architecture: Literal["lstm", "patchtst", "itransformer"] = "lstm",
        lookback: int = 30,
        epochs: int = 25,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        device: str | None = None,
        seed: int = 42,
        epsilon: float = 1e-8,
    ) -> None:
        self.architecture = architecture.lower()
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if is_cuda_executable() else "cpu"
        self.seed = seed
        self.epsilon = epsilon

        self.net: nn.Module | None = None
        self.smearing_factor: float = 1.0
        self.feature_names: list[str] = []
        self.train_history: list[float] = []

    def _build_network(self, input_dim: int) -> nn.Module:
        torch.manual_seed(self.seed)
        if self.architecture == "lstm":
            return LSTMVolatilityNet(input_dim=input_dim, hidden_dim=48, num_layers=2)
        elif self.architecture == "patchtst":
            return PatchTSTVolatilityNet(
                input_dim=input_dim,
                lookback=self.lookback,
                patch_len=6,
                stride=3,
                d_model=32,
                nhead=4,
                num_layers=2,
            )
        elif self.architecture == "itransformer":
            return iTransformerVolatilityNet(
                input_dim=input_dim,
                lookback=self.lookback,
                d_model=32,
                nhead=4,
                num_layers=2,
            )
        else:
            raise ValueError(f"Unknown deep architecture: {self.architecture}")

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> "DeepVolatilityModel":
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        self.feature_names = list(X_df.columns)
        clean_df = pd.concat([X_df, y.rename("target")], axis=1).dropna()
        X_mat = clean_df[self.feature_names].values
        y_vec = clean_df["target"].values

        dataset = SequenceDataset(X_mat, y_vec, lookback=self.lookback)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.net = self._build_network(input_dim=X_mat.shape[1]).to(self.device)
        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        self.net.train()
        for _epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                pred = self.net(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(batch_y)
            self.train_history.append(epoch_loss / len(dataset))

        # Calculate in-sample residuals for Duan's smearing factor
        self.net.eval()
        eval_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        in_sample_preds = []
        with torch.no_grad():
            for batch_x, _ in eval_loader:
                batch_x = batch_x.to(self.device)
                preds = self.net(batch_x)
                in_sample_preds.extend(preds.cpu().numpy())

        # Align with targets starting from lookback - 1
        y_aligned = y_vec[self.lookback - 1 :]
        residuals = y_aligned - np.array(in_sample_preds)
        self.smearing_factor = float(np.mean(np.exp(2.0 * residuals)))

        return self

    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        if self.net is None:
            raise ValueError("DeepVolatilityModel must be fit before calling predict.")

        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        X_mat = X_df[self.feature_names].values
        self.net.eval()

        if len(X_mat) < self.lookback:
            # Insufficient lookback: pad with initial row
            pad_len = self.lookback - len(X_mat)
            pad_block = np.repeat(X_mat[[0]], pad_len, axis=0)
            X_mat = np.vstack([pad_block, X_mat])

        dataset = SequenceDataset(X_mat, lookback=self.lookback)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        preds_list = []
        with torch.no_grad():
            for batch_x in loader:
                batch_x = batch_x.to(self.device)
                pred = self.net(batch_x)
                preds_list.extend(pred.cpu().numpy())

        # Prepend initial lookback rows with median prediction
        log_preds = np.array(preds_list)
        if len(log_preds) < len(X):
            prefix_len = len(X) - len(log_preds)
            prefix = np.full(prefix_len, np.median(log_preds))
            log_preds = np.concatenate([prefix, log_preds])

        # Back-transform to variance scale with smearing factor
        var_preds = np.exp(2.0 * log_preds) * self.smearing_factor
        return np.maximum(var_preds, self.epsilon)

    def get_params(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "lookback": self.lookback,
            "epochs": self.epochs,
            "smearing_factor": self.smearing_factor,
            "final_train_loss": self.train_history[-1] if self.train_history else None,
        }
