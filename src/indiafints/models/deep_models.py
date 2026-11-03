"""Deep sequence models (LSTM, PatchTST, iTransformer) implemented in PyTorch.

GPU Acceleration Notes
----------------------
When a CUDA device with compute capability >= 8.0 (Ampere/Hopper/Blackwell) is
available, three hardware-level speedups are enabled automatically:

1. **TF32**: On Ampere+ GPUs, CUDA matrix-multiply units support TF32 arithmetic
   (10-bit mantissa), which gives ~3–8× throughput vs FP32 with negligible
   numerical difference for training. Enabled via:
       torch.backends.cuda.matmul.allow_tf32 = True
       torch.backends.cudnn.allow_tf32 = True

2. **Automatic Mixed Precision (AMP)**: The forward pass runs in float16 (or
   bfloat16 on Ampere), reducing VRAM bandwidth by 2× and enabling Tensor Core
   utilisation at 16-bit precision. The GradScaler prevents gradient underflow
   by scaling losses before backward() and unscaling before the optimiser step.
   If the GPU is float16 unsafe (e.g. CC < 7.5), AMP falls back gracefully to
   FP32 without error.

3. **pin_memory + non_blocking**: DataLoader pre-pins batches in page-locked
   host RAM, then streams them to GPU asynchronously (DMA), overlapping data
   transfer with compute.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from indiafints.models.base import VolatilityModel

# ── GPU global config ──────────────────────────────────────────────────────────
# Allow TF32 on Ampere+ (CC 8.0+) and Blackwell (CC 12.0).
# TF32 is a pure hardware decision — numerics remain effectively FP32 for
# typical ML loss curves; the mantissa is 10-bit instead of 23-bit.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Do NOT set torch.set_num_threads() here unconditionally — that's handled by
# ResourceManager.  We only clamp upward if somehow the system left it at 1.
if torch.get_num_threads() < 2:  # pragma: no cover
    torch.set_num_threads(2)


def is_cuda_executable() -> bool:
    """Check if CUDA is both available and actually executable on this GPU.

    Returns True only if a real CUDA tensor op succeeds without raising.
    torch.cuda.is_available() alone is insufficient for Blackwell/cc12 with a
    cu126 wheel — it returns True but ops immediately raise AcceleratorError.
    """
    if not torch.cuda.is_available():
        return False
    try:
        _ = torch.zeros(1, device="cuda") + 1
        return True
    except Exception:
        return False


def _amp_dtype(device: str) -> torch.dtype:
    """Select the best AMP dtype for the detected device.

    - CUDA CC >= 8.0 (Ampere/Hopper/Blackwell): bfloat16 (superior numerical
      range, no GradScaler needed, supported by Tensor Cores).
    - CUDA CC 7.5 (Turing / T4): float16.
    - CPU: bfloat16 (torch >= 2.0 has native bfloat16 AMP on CPU via MKLDNN).
    - Anything else: float32 (AMP disabled).
    """
    if device.startswith("cuda") and torch.cuda.is_available():
        cc_major = torch.cuda.get_device_capability(0)[0]
        if cc_major >= 8:
            return torch.bfloat16
        elif cc_major >= 7:
            return torch.float16
    return torch.float32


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


class DeepVolatilityModel(VolatilityModel):
    """PyTorch wrapper integrating LSTM, PatchTST, and iTransformer.

    Device Selection
    ----------------
    If ``device=None`` (default), the model auto-detects:
    - CUDA is tried first via ``is_cuda_executable()`` (not just
      ``is_available()``) to guard against kernel incompatibility on
      Blackwell/cc12 GPUs with older torch wheels.
    - Falls back to CPU if CUDA is unavailable or raises.

    AMP Strategy
    ------------
    On CUDA CC >= 8.0 (Ampere/Blackwell): bfloat16 autocast.
    On CUDA CC 7.5 (Turing): float16 autocast + GradScaler.
    On CPU or CC < 7.5: no AMP (FP32 throughout).

    The ``use_amp`` flag can force-disable AMP at construction time.
    """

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
        use_amp: bool = True,
    ) -> None:
        self.architecture = architecture.lower()
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.epsilon = epsilon
        self.use_amp = use_amp

        # Device selection
        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if is_cuda_executable() else "cpu"

        # AMP dtype selection: bfloat16 on Ampere+, float16 on Turing, float32 elsewhere
        self._amp_dtype = _amp_dtype(self.device)
        self._amp_enabled = use_amp and (self._amp_dtype != torch.float32)

        # float16 on CC 7.5 requires GradScaler to avoid underflow; bfloat16 does not
        self._use_scaler = self._amp_enabled and (self._amp_dtype == torch.float16)
        self._scaler: torch.cuda.amp.GradScaler | None = None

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

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> DeepVolatilityModel:
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        self.feature_names = list(X_df.columns)
        clean_df = pd.concat([X_df, y.rename("target")], axis=1).dropna()
        X_mat = clean_df[self.feature_names].values
        y_vec = clean_df["target"].values

        dataset = SequenceDataset(X_mat, y_vec, lookback=self.lookback)

        # pin_memory only helps when device is CUDA (avoids a redundant page-lock on CPU)
        use_pin = self.device.startswith("cuda")
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=use_pin,
            num_workers=0,  # Windows multiprocessing with DataLoader is unreliable; keep 0
        )

        self.net = self._build_network(input_dim=X_mat.shape[1]).to(self.device)
        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        # Initialise GradScaler only when float16 AMP is active
        if self._use_scaler:
            self._scaler = torch.cuda.amp.GradScaler()

        self.net.train()
        for _epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in loader:
                # non_blocking=True overlaps CPU->GPU DMA with previous kernel execution
                batch_x = batch_x.to(self.device, non_blocking=use_pin)
                batch_y = batch_y.to(self.device, non_blocking=use_pin)

                optimizer.zero_grad(set_to_none=True)  # faster than zero_grad()

                with torch.amp.autocast(
                    device_type=self.device.split(":")[0],
                    dtype=self._amp_dtype,
                    enabled=self._amp_enabled,
                ):
                    pred = self.net(batch_x)
                    loss = criterion(pred, batch_y)

                if self._use_scaler and self._scaler is not None:
                    self._scaler.scale(loss).backward()
                    self._scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                    self._scaler.step(optimizer)
                    self._scaler.update()
                else:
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
                with torch.amp.autocast(
                    device_type=self.device.split(":")[0],
                    dtype=self._amp_dtype,
                    enabled=self._amp_enabled,
                ):
                    preds = self.net(batch_x)
                in_sample_preds.extend(preds.cpu().float().numpy())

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
                with torch.amp.autocast(
                    device_type=self.device.split(":")[0],
                    dtype=self._amp_dtype,
                    enabled=self._amp_enabled,
                ):
                    pred = self.net(batch_x)
                preds_list.extend(pred.cpu().float().numpy())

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
            "device": self.device,
            "amp_enabled": self._amp_enabled,
            "amp_dtype": str(self._amp_dtype),
            "smearing_factor": self.smearing_factor,
            "final_train_loss": self.train_history[-1] if self.train_history else None,
        }
