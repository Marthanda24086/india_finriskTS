"""Non-negotiable leakage test suite (Rule R4 Time Safety & Rule R5 Test Lock)."""

import numpy as np
import pandas as pd

from indiafints.data.preprocessing import compute_log_returns
from indiafints.features.builder import FeatureBuilder, RobustTrainScaler
from indiafints.features.volatility import build_volatility_features
from indiafints.targets.realised_volatility import compute_realised_variance, compute_target_dataset


def create_synthetic_market_data(n_days: int = 200) -> pd.DataFrame:
    """Creates synthetic market DataFrame with dates and prices."""
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    np.random.seed(42)
    daily_rets = np.random.normal(0.0005, 0.015, size=n_days)
    prices = 10000.0 * np.exp(np.cumsum(daily_rets))

    df = pd.DataFrame(
        {
            "target_open": prices * 0.998,
            "target_high": prices * 1.008,
            "target_low": prices * 0.992,
            "target_close": prices,
            "target_volume": 100000,
            "banknifty_close": prices * 1.8,
            "indiavix_close": np.clip(15.0 + np.random.normal(0, 2, size=n_days), 10, 40),
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def test_leakage_1_future_perturbation_invariance():
    """Leakage Test 1: Perturbing future price at t+k must NOT alter features at origin t."""
    df1 = create_synthetic_market_data(100)
    df2 = df1.copy()

    # Perturb prices starting at index 50 into the future
    perturb_idx = 50
    df2.iloc[perturb_idx:, df2.columns.get_loc("target_close")] *= 1.5

    ret1 = compute_log_returns(df1["target_close"])
    ret2 = compute_log_returns(df2["target_close"])

    vol_feats1 = build_volatility_features(df1["target_close"], ret1, rolling_windows=[5, 20])
    vol_feats2 = build_volatility_features(df2["target_close"], ret2, rolling_windows=[5, 20])

    # All rows strictly before perturb_idx must be completely identical
    past_vol1 = vol_feats1.iloc[:perturb_idx].dropna()
    past_vol2 = vol_feats2.iloc[:perturb_idx].dropna()

    pd.testing.assert_frame_equal(past_vol1, past_vol2)


def test_leakage_2_target_lookahead_isolation():
    """Leakage Test 2: Target RV_{t, t+5} uses strictly r_{t+1}...r_{t+5} and excludes r_t."""
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    returns = pd.Series(
        [0.01, 0.02, -0.01, 0.03, -0.02, 0.015, -0.01, 0.02, 0.005, -0.01], index=dates
    )

    target_rv = compute_realised_variance(returns, horizon=5)

    # For origin t = 1 (2020-01-02):
    # Future returns should be index 2, 3, 4, 5, 6:
    expected_sum = (returns.iloc[2:7] ** 2).sum()
    assert np.isclose(target_rv.iloc[1], expected_sum, atol=1e-12)

    # Perturbing return at t=1 must NOT alter target at t=1
    returns_perturbed = returns.copy()
    returns_perturbed.iloc[1] = 0.999  # Massive shock at t=1

    target_rv_perturbed = compute_realised_variance(returns_perturbed, horizon=5)
    assert np.isclose(target_rv.iloc[1], target_rv_perturbed.iloc[1], atol=1e-12)

    # But perturbing return at t=2 (future) MUST alter target at t=1
    returns_perturbed.iloc[2] = 0.999
    target_rv_perturbed2 = compute_realised_variance(returns_perturbed, horizon=5)
    assert not np.isclose(target_rv.iloc[1], target_rv_perturbed2.iloc[1])


def test_leakage_3_train_only_scaler_isolation():
    """Leakage Test 3: Preprocessing scalers fit strictly on train; val/test extremes do not contaminate train."""
    np.random.seed(42)
    X_train = pd.DataFrame({"feat1": np.random.normal(10, 2, size=100)})
    X_test_clean = pd.DataFrame({"feat1": np.random.normal(10, 2, size=50)})
    X_test_extreme = X_test_clean.copy()
    # Inject 10,000x extreme outliers in test set
    X_test_extreme.iloc[0:5] = 100000.0

    scaler = RobustTrainScaler()
    scaler.fit(X_train)

    scaled_train1 = scaler.transform(X_train)
    _ = scaler.transform(X_test_clean)

    # Re-verify scaler parameters
    median_val = scaler.medians["feat1"]
    iqr_val = scaler.iqrs["feat1"]

    # Transform extreme test
    _ = scaler.transform(X_test_extreme)

    # Scaler internal parameters MUST remain unaffected by test data
    assert scaler.medians["feat1"] == median_val
    assert scaler.iqrs["feat1"] == iqr_val

    # Scaled training values must be completely identical
    scaled_train2 = scaler.transform(X_train)
    pd.testing.assert_frame_equal(scaled_train1, scaled_train2)


def test_leakage_4_target_horizon_last_rows_nan():
    """Leakage Test 4: For horizon h=5, the last 5 rows of target must be NaN."""
    df = create_synthetic_market_data(50)
    returns = compute_log_returns(df["target_close"])
    targets = compute_target_dataset(df, returns, horizon=5)

    last_5_rv = targets["target_rv_5d"].iloc[-5:]
    assert last_5_rv.isna().all(), "Last 5 rows of target must be NaN (future unobserved)"

    # Row -6 must be valid (not NaN)
    row_6th_from_end = targets["target_rv_5d"].iloc[-6]
    assert not np.isnan(row_6th_from_end)


def test_leakage_5_shuffled_future_invariance():
    """Leakage Test 5: Re-ordering or corrupting future rows in test set does not alter past features."""
    df = create_synthetic_market_data(120)
    config = {
        "feature_groups": {
            "returns": {"lags": [1, 5], "cumulative_windows": [5]},
            "volatility": {"rolling_windows": [5, 20], "ewma_spans": [10]},
            "cross_asset": {},
        },
        "target": {"horizon_days": 5},
    }

    builder = FeatureBuilder(config)
    X1, _ = builder.build_raw_features(df)

    # Corrupt last 20 rows of df
    df_corrupted = df.copy()
    df_corrupted.iloc[-20:, df.columns.get_loc("target_close")] = 99999.0
    df_corrupted.iloc[-20:, df.columns.get_loc("target_high")] = 100000.0

    X2, _ = builder.build_raw_features(df_corrupted)

    # Rows up to index -20 must match exactly
    X1_past = X1.iloc[:-20].dropna()
    X2_past = X2.iloc[:-20].dropna()

    pd.testing.assert_frame_equal(X1_past, X2_past)
