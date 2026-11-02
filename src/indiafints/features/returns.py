"""Return-based features (lags, squares, absolute values, cumulative momentum)."""

import numpy as np
import pandas as pd


def build_return_features(
    returns: pd.Series,
    lags: list[int] | None = None,
    cumulative_windows: list[int] | None = None,
    prefix: str = "ret",
) -> pd.DataFrame:
    """Computes return-based features available at close of day t.

    Features generated:
    - Lagged returns: r_{t-k}
    - Squared returns: r_{t-k}^2
    - Absolute returns: |r_{t-k}|
    - Cumulative returns: sum_{i=0}^{W-1} r_{t-i}
    - Sign indicators: sign(r_{t-k})
    """
    if lags is None:
        lags = [1, 2, 3, 5, 10, 21]
    if cumulative_windows is None:
        cumulative_windows = [5, 10, 21]

    feats = {}

    # Lag 0 is day t return (available at close of day t)
    feats[f"{prefix}_lag0"] = returns
    feats[f"{prefix}_sq_lag0"] = returns**2
    feats[f"{prefix}_abs_lag0"] = returns.abs()
    feats[f"{prefix}_sign_lag0"] = np.sign(returns)

    # Historical lags
    for lag in lags:
        lag_ret = returns.shift(lag)
        feats[f"{prefix}_lag{lag}"] = lag_ret
        feats[f"{prefix}_sq_lag{lag}"] = lag_ret**2
        feats[f"{prefix}_abs_lag{lag}"] = lag_ret.abs()

    # Cumulative / momentum returns over past W trading days
    for w in cumulative_windows:
        feats[f"{prefix}_cum_{w}d"] = returns.rolling(window=w).sum()

    df_feats = pd.DataFrame(feats, index=returns.index)
    return df_feats
