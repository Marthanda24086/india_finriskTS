"""Preprocessing utilities: log returns, QLIKE loss, config loading, and environment info."""

import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute continuously compounded log returns r_t = ln(P_t / P_{t-1}).

    Returns:
        pd.Series aligned with prices, with the first entry as NaN.
    """
    if (prices <= 0).any():
        raise ValueError("Prices must be strictly positive to compute log returns.")
    return np.log(prices / prices.shift(1))


def compute_qlike(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    epsilon: float = 1e-8,
) -> float:
    """Compute the Quasi-Likelihood (QLIKE) loss for variance forecasts (Patton 2011).

    QLIKE(y, h) = y / h - ln(y / h) - 1  (equivalently: ln(h) + y / h)

    Args:
        y_true: True realised variance (> 0).
        y_pred: Predicted variance (> 0).
        epsilon: Floor value to ensure numerical stability.

    Returns:
        Mean QLIKE loss across observations.
    """
    y = np.maximum(np.asarray(y_true, dtype=float), epsilon)
    h = np.maximum(np.asarray(y_pred, dtype=float), epsilon)

    qlike_vals = np.log(h) + (y / h)
    return float(np.mean(qlike_vals))


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_git_commit_hash() -> str:
    """Get current git commit hash, or 'uncommitted' if unavailable."""
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("ascii")
            .strip()
        )
        return commit
    except Exception:
        return "unversioned"


def get_environment_info() -> dict[str, Any]:
    """Capture reproducibility environment details (Rule R7)."""
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "git_commit": get_git_commit_hash(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
