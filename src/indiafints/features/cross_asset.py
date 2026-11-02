"""Cross-asset and market sentiment features (Bank NIFTY, India VIX)."""

import numpy as np
import pandas as pd


def build_cross_asset_features(
    target_returns: pd.Series,
    target_vol_20d: pd.Series,
    aligned_df: pd.DataFrame,
    prefix: str = "cross",
) -> pd.DataFrame:
    """Computes cross-asset interaction features available at close of day t.

    Features generated:
    - NIFTY Bank returns, rolling correlation, covariance, and beta vs NIFTY 50
    - India VIX levels and changes (1d, 5d)
    - Volatility Risk Premium (VRP) spread: VIX - Trailing 20d Realised Vol
    - VIX to realised volatility ratio
    """
    feats = {}

    # 1. NIFTY Bank interactions
    if "banknifty_close" in aligned_df.columns:
        bank_ret = np.log(aligned_df["banknifty_close"] / aligned_df["banknifty_close"].shift(1))
        feats[f"{prefix}_bank_ret_lag0"] = bank_ret
        feats[f"{prefix}_bank_ret_lag1"] = bank_ret.shift(1)
        feats[f"{prefix}_relative_ret_bank"] = bank_ret - target_returns

        for w in [20, 60]:
            roll_cov = target_returns.rolling(window=w).cov(bank_ret)
            roll_var_target = target_returns.rolling(window=w).var()
            feats[f"{prefix}_bank_corr_{w}d"] = target_returns.rolling(window=w).corr(bank_ret)
            feats[f"{prefix}_bank_cov_{w}d"] = roll_cov
            feats[f"{prefix}_bank_beta_{w}d"] = roll_cov / roll_var_target.replace(0, np.nan)

    # 2. India VIX interactions
    if "indiavix_close" in aligned_df.columns:
        vix = aligned_df["indiavix_close"]
        feats[f"{prefix}_vix_level"] = vix
        feats[f"{prefix}_vix_diff_1d"] = vix.diff(1)
        feats[f"{prefix}_vix_diff_5d"] = vix.diff(5)
        feats[f"{prefix}_vix_log_diff_1d"] = np.log(vix / vix.shift(1))

        # Annualized trailing 20-day realized volatility in percentage scale
        ann_rv_20d = target_vol_20d * np.sqrt(252.0) * 100.0

        # Volatility Risk Premium spread (Implied - Realised)
        feats[f"{prefix}_vrp_spread_20d"] = vix - ann_rv_20d
        # Implied to Realised ratio
        feats[f"{prefix}_vix_rv_ratio_20d"] = vix / ann_rv_20d.replace(0, np.nan)

    df_feats = pd.DataFrame(feats, index=target_returns.index)
    return df_feats
