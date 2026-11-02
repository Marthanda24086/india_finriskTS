"""Volatility and risk features (rolling vol, EWMA, semivariance, drawdown)."""

import numpy as np
import pandas as pd


def build_volatility_features(
    prices: pd.Series,
    returns: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    rolling_windows: list[int] | None = None,
    ewma_spans: list[int] | None = None,
    prefix: str = "vol",
) -> pd.DataFrame:
    """Computes historical volatility features available at close of day t.

    Features generated:
    - Rolling standard deviations (raw and annualized)
    - Exponentially Weighted Moving Average (EWMA) volatility
    - Downside semivariance (leverage effect proxy)
    - Volatility-of-volatility (vol of rolling 20d vol)
    - Rolling drawdown over 20d and 60d
    - Range-based Parkinson volatility (if High/Low provided)
    """
    if rolling_windows is None:
        rolling_windows = [5, 10, 20, 30, 60]
    if ewma_spans is None:
        ewma_spans = [10, 20, 60]

    feats = {}
    ann_factor = np.sqrt(252.0)

    # 1. Rolling Volatilities
    for w in rolling_windows:
        r_vol = returns.rolling(window=w).std()
        feats[f"{prefix}_roll_std_{w}d"] = r_vol
        feats[f"{prefix}_roll_ann_{w}d"] = r_vol * ann_factor

        # Realised variance proxy over past w days: sum_{i=0}^{w-1} r_{t-i}^2
        feats[f"{prefix}_past_rv_{w}d"] = (returns**2).rolling(window=w).sum()

    # 2. EWMA Volatility
    for span in ewma_spans:
        ewma_var = returns.ewm(span=span).var()
        feats[f"{prefix}_ewma_{span}d"] = np.sqrt(ewma_var)

    # 3. Downside Semivariance (sum of r^2 where r < 0 over past W days)
    neg_ret_sq = returns.where(returns < 0, 0.0) ** 2
    for w in [20, 60]:
        feats[f"{prefix}_downside_semivar_{w}d"] = neg_ret_sq.rolling(window=w).mean()

    # 4. Volatility-of-Volatility
    vol_20d = feats[f"{prefix}_roll_std_20d"]
    feats[f"{prefix}_vol_of_vol_20d"] = vol_20d.rolling(window=20).std()

    # 5. Rolling Drawdown from peak over past W days
    for w in [20, 60]:
        roll_max = prices.rolling(window=w).max()
        feats[f"{prefix}_drawdown_{w}d"] = (prices - roll_max) / roll_max

    # 6. Parkinson Range Volatility (if High/Low available)
    if high is not None and low is not None:
        pv_daily = (np.log(high / low) ** 2) / (4.0 * np.log(2.0))
        for w in [5, 20]:
            feats[f"{prefix}_parkinson_{w}d"] = np.sqrt(pv_daily.rolling(window=w).mean() * 252.0)

    df_feats = pd.DataFrame(feats, index=returns.index)
    return df_feats
