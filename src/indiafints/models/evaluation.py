"""Forecast evaluation metrics and statistical hypothesis testing (QLIKE, MSE, DM-test)."""

import numpy as np
import pandas as pd
from scipy import stats

from indiafints.data.preprocessing import compute_qlike


def evaluate_forecasts(
    y_true_var: np.ndarray | pd.Series,
    y_pred_var: np.ndarray | pd.Series,
    epsilon: float = 1e-8,
) -> dict[str, float]:
    """Computes comprehensive volatility evaluation metrics on variance and vol scales.

    Metrics:
    - qlike: Quasi-Likelihood loss on variance scale (Patton 2011, robust to proxy noise)
    - mse_var: Mean Squared Error on variance scale
    - mae_vol: Mean Absolute Error on volatility scale (sqrt(RV))
    - rmse_vol: Root Mean Squared Error on volatility scale (sqrt(RV))
    - mae_vol_annual_pct: MAE on annualized percentage volatility scale
    - rmse_vol_annual_pct: RMSE on annualized percentage volatility scale
    """
    y = np.maximum(np.asarray(y_true_var, dtype=float), epsilon)
    h = np.maximum(np.asarray(y_pred_var, dtype=float), epsilon)

    # 1. Variance scale metrics
    qlike = compute_qlike(y, h, epsilon=epsilon)
    mse_var = float(np.mean((y - h) ** 2))

    # 2. Volatility scale metrics (RVOL = sqrt(RV))
    vol_true = np.sqrt(y)
    vol_pred = np.sqrt(h)
    mae_vol = float(np.mean(np.abs(vol_true - vol_pred)))
    rmse_vol = float(np.sqrt(np.mean((vol_true - vol_pred) ** 2)))

    # 3. Annualized percentage scale (vol * sqrt(252/5) * 100)
    ann_factor = np.sqrt(252.0 / 5.0) * 100.0
    mae_ann = mae_vol * ann_factor
    rmse_ann = rmse_vol * ann_factor

    floored_count = int(np.sum(np.asarray(y_pred_var) <= epsilon))

    return {
        "qlike": qlike,
        "mse_var": mse_var,
        "mae_vol": mae_vol,
        "rmse_vol": rmse_vol,
        "mae_vol_annual_pct": mae_ann,
        "rmse_vol_annual_pct": rmse_ann,
        "floored_count": floored_count,
    }


def compute_loss_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    loss: str = "qlike",
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute element-wise loss sequence."""
    y = np.maximum(y_true, epsilon)
    h = np.maximum(y_pred, epsilon)
    if loss.lower() == "qlike":
        return np.log(h) + (y / h)
    elif loss.lower() == "mse":
        return (y - h) ** 2
    elif loss.lower() == "mae":
        return np.abs(np.sqrt(y) - np.sqrt(h))
    else:
        raise ValueError(f"Unknown loss type: {loss}")


def diebold_mariano_test(
    y_true_var: np.ndarray | pd.Series,
    pred_a_var: np.ndarray | pd.Series,
    pred_b_var: np.ndarray | pd.Series,
    loss: str = "qlike",
    h: int = 5,
    epsilon: float = 1e-8,
) -> tuple[float, float]:
    """Diebold-Mariano test with Newey-West spectral variance for MA(h-1) errors.

    Tests H0: E[loss_a - loss_b] = 0 vs H1: E[loss_a - loss_b] != 0.

    Args:
        y_true_var: Realised variance target.
        pred_a_var: Forecasts from Model A.
        pred_b_var: Forecasts from Model B.
        loss: Loss function ('qlike', 'mse', 'mae').
        h: Forecast horizon (default 5, implies truncation lag q = 4).

    Returns:
        (dm_statistic, p_value)
    """
    y = np.asarray(y_true_var, dtype=float)
    pa = np.asarray(pred_a_var, dtype=float)
    pb = np.asarray(pred_b_var, dtype=float)

    la = compute_loss_series(y, pa, loss=loss, epsilon=epsilon)
    lb = compute_loss_series(y, pb, loss=loss, epsilon=epsilon)

    # Loss differential d_t = la_t - lb_t
    d = la - lb

    # Handle exact identical forecasts
    if np.allclose(d, 0.0, atol=1e-12):
        return 0.0, 1.0

    t_len = len(d)
    if t_len < h + 2:
        raise ValueError(f"Sample length {t_len} too short for DM test with horizon {h}")

    d_mean = np.mean(d)

    # Newey-West spectral variance estimator with lag q = h - 1
    q = max(h - 1, 1)
    gamma_0 = np.var(d, ddof=0)
    gamma_sum = 0.0

    for j in range(1, q + 1):
        weight = 1.0 - (j / (q + 1.0))  # Bartlett kernel
        cov_j = np.mean((d[j:] - d_mean) * (d[:-j] - d_mean))
        gamma_sum += 2.0 * weight * cov_j

    lr_var = gamma_0 + gamma_sum

    if lr_var <= 0:
        # Fallback to simple sample variance if spectral estimator is non-positive
        lr_var = gamma_0

    dm_stat = float(d_mean / np.sqrt(lr_var / t_len))
    # Two-sided p-value
    p_val = float(2.0 * (1.0 - stats.norm.cdf(np.abs(dm_stat))))

    return dm_stat, p_val
