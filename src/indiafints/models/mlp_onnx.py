"""Compact MLP Volatility Model and ONNX / DirectML inference engine.

Designed for edge / NPU / DirectML deployment on AMD Ryzen AI processors.
Uses static input shapes and standard operators (MatMul, Relu, Add) to maximize
hardware mapping compatibility across AMD XDNA NPU and DirectML HAL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

from indiafints.models.base import VolatilityModel


class CompactVolatilityMLP(nn.Module):
    """Compact 3-layer MLP for fast edge/NPU inference."""

    def __init__(self, input_dim: int = 65, hidden_1: int = 64, hidden_2: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, input_dim) -> (batch_size, 1)
        return self.net(x).squeeze(-1)


class OnnxVolatilityModel(VolatilityModel):
    """ONNX Runtime inference wrapper supporting DirectML (AMD NPU / iGPU) and CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        provider: str = "CPUExecutionProvider",
        epsilon: float = 1e-8,
        smearing_factor: float = 1.0,
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.provider = provider
        self.epsilon = epsilon
        self.smearing_factor = smearing_factor

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        available_providers = ort.get_available_providers()
        selected_providers = (
            [provider] if provider in available_providers else ["CPUExecutionProvider"]
        )

        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_options,
            providers=selected_providers,
        )
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series | None = None) -> OnnxVolatilityModel:
        """Pretrained model wrapper; fit is a no-op."""
        return self

    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        if isinstance(X, pd.Series):
            x_mat = X.to_frame().values.astype(np.float32)
        else:
            x_mat = X.values.astype(np.float32)

        inputs = {self.input_name: x_mat}
        raw_outputs = self.session.run([self.output_name], inputs)[0]
        log_preds = np.asarray(raw_outputs).reshape(-1)

        # Back-transform from log-RVOL to variance scale with smearing factor:
        # RV = exp(2 * log_preds) * smearing_factor
        var_preds = np.exp(2.0 * log_preds) * self.smearing_factor
        return np.maximum(var_preds, self.epsilon)

    def get_params(self) -> dict[str, Any]:
        return {
            "onnx_path": self.onnx_path,
            "provider": self.active_provider,
            "smearing_factor": self.smearing_factor,
        }


def export_mlp_to_onnx(
    model: nn.Module,
    input_dim: int,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export PyTorch MLP model to ONNX format and validate structure."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(out_file),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["log_rvol_pred"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "log_rvol_pred": {0: "batch_size"},
        },
        dynamo=False,
    )

    # Validate ONNX model with onnx checker
    onnx_proto = onnx.load(str(out_file))
    onnx.checker.check_model(onnx_proto)
    return out_file
