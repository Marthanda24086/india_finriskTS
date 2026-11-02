"""Realised variance and range-based volatility targets (horizon h=5)."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_future_sum(series: pd.Series, horizon: int = 5) -> pd.Series:
    """Compute strictly future sum of a series over the next `horizon` periods.

    For origin t, returns sum_{i=1}^{horizon} series_{t+i}.
    The value at t does NOT include series_t.
    Last `horizon` rows will be NaN.
    """
    # Shift forward by 1 so that the window excludes t, then roll forward
    future_sums = series.iloc[::-1].rolling(window=horizon).sum().iloc[::-1].shift(-1)
    return future_sums


def compute_realised_variance(returns: pd.Series, horizon: int = 5) -> pd.Series:
    """Compute primary 5-day close-to-close realised variance target: RV_{t, t+5} = sum_{i=1}^5 r_{t+i}^2.

    Origin t uses strictly future returns r_{t+1} ... r_{t+5}.
    """
    sq_ret = returns**2
    return compute_future_sum(sq_ret, horizon=horizon)


def compute_parkinson_variance(high: pd.Series, low: pd.Series, horizon: int = 5) -> pd.Series:
    """Compute 5-day Parkinson range-based variance proxy:

    daily_var_t = (ln(High_t) - ln(Low_t))^2 / (4 * ln(2))
    target_t = sum_{i=1}^5 daily_var_{t+i}
    """
    if (high <= 0).any() or (low <= 0).any():
        raise ValueError("High and Low prices must be strictly positive.")
    daily_pv = (np.log(high / low) ** 2) / (4.0 * np.log(2.0))
    return compute_future_sum(daily_pv, horizon=horizon)


def compute_garman_klass_variance(
    open_p: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, horizon: int = 5
) -> pd.Series:
    """Compute 5-day Garman-Klass range-based variance proxy:

    daily_var_t = 0.5 * ln(High/Low)^2 - (2*ln(2)-1) * ln(Close/Open)^2
    target_t = sum_{i=1}^5 daily_var_{t+i}
    """
    term1 = 0.5 * (np.log(high / low) ** 2)
    term2 = (2.0 * np.log(2.0) - 1.0) * (np.log(close / open_p) ** 2)
    daily_gk = term1 - term2
    return compute_future_sum(daily_gk, horizon=horizon)


def compute_target_dataset(
    df: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 5,
    open_col: str = "target_open",
    high_col: str = "target_high",
    low_col: str = "target_low",
    close_col: str = "target_close",
) -> pd.DataFrame:
    """Generates all target representations and robustness metrics for horizon h.

    Columns produced:
    - target_rv_5d: primary realised variance
    - target_rvol_5d: realised volatility sqrt(RV)
    - target_log_rvol_5d: log(RVOL) (modelling scale for ML)
    - target_annualized_rvol_5d: annualized percentage volatility
    - target_parkinson_5d: Parkinson robustness proxy
    - target_garman_klass_5d: Garman-Klass robustness proxy
    """
    rv = compute_realised_variance(returns, horizon=horizon)
    rvol = np.sqrt(rv)
    log_rvol = np.log(rvol)
    # Annualize 5-day vol to 252 days: vol * sqrt(252 / 5) * 100
    ann_factor = np.sqrt(252.0 / horizon) * 100.0
    ann_rvol = rvol * ann_factor

    parkinson = compute_parkinson_variance(df[high_col], df[low_col], horizon=horizon)
    gk = compute_garman_klass_variance(
        df[open_col], df[high_col], df[low_col], df[close_col], horizon=horizon
    )

    targets = pd.DataFrame(
        {
            "target_rv_5d": rv,
            "target_rvol_5d": rvol,
            "target_log_rvol_5d": log_rvol,
            "target_annualized_rvol_5d": ann_rvol,
            "target_parkinson_5d": parkinson,
            "target_garman_klass_5d": gk,
        },
        index=df.index,
    )
    targets.index.name = "Date"
    return targets
