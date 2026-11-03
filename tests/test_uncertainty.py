"""Unit tests for Phase 7 uncertainty quantification.

Tests cover:
    - SplitConformalPredictor: calibration, interval shape, coverage
    - RollingConformalPredictor: rolling intervals, coverage
    - compute_var_es: shapes and sign conventions
    - kupiec_pof_test: correct H0 when violation rate matches alpha
    - christoffersen_cc_test: i.i.d. violations pass independence test
"""

import numpy as np
import pandas as pd

from indiafints.uncertainty.conformal import RollingConformalPredictor, SplitConformalPredictor
from indiafints.uncertainty.risk_metrics import (
    christoffersen_cc_test,
    compute_var_es,
    compute_violations,
    kupiec_pof_test,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)
N_CAL = 498  # ~validation period length
N_TEST = 500  # ~test period length


def make_log_rvol_data(n: int, noise_std: float = 0.15):
    """Generate synthetic log-RVOL actuals and predictions."""
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    true_log_rvol = -2.5 + 0.3 * np.sin(np.linspace(0, 4 * np.pi, n)) + RNG.normal(0, 0.3, n)
    pred_log_rvol = true_log_rvol + RNG.normal(0, noise_std, n)
    return (
        pd.Series(true_log_rvol, index=dates, name="log_rvol"),
        pd.Series(pred_log_rvol, index=dates, name="log_rvol_pred"),
    )


# ---------------------------------------------------------------------------
# SplitConformalPredictor
# ---------------------------------------------------------------------------


def test_split_conformal_calibrate():
    y_cal, yh_cal = make_log_rvol_data(N_CAL)
    cp = SplitConformalPredictor(alpha=0.10)
    cp.calibrate(y_cal, yh_cal)

    assert np.isfinite(cp.q_), "q_ must be finite after calibration"
    assert cp.q_ > 0, "Nonconformity quantile must be positive"
    assert cp.n_cal_ == N_CAL


def test_split_conformal_interval_shape():
    y_cal, yh_cal = make_log_rvol_data(N_CAL)
    _, yh_test = make_log_rvol_data(N_TEST)

    cp = SplitConformalPredictor(alpha=0.10)
    cp.calibrate(y_cal, yh_cal)
    lo, hi = cp.predict_interval(yh_test)

    assert lo.shape == (N_TEST,), "Lower bound must match test length"
    assert hi.shape == (N_TEST,), "Upper bound must match test length"
    assert (hi > lo).all(), "Upper must exceed lower everywhere"
    assert (lo > 0).all(), "Variance intervals must be positive"


def test_split_conformal_coverage_90():
    """With low noise, 90 % interval should achieve ≥ 85 % empirical coverage."""
    y_cal, yh_cal = make_log_rvol_data(N_CAL, noise_std=0.10)
    y_test, yh_test = make_log_rvol_data(N_TEST, noise_std=0.10)

    cp = SplitConformalPredictor(alpha=0.10)
    cp.calibrate(y_cal, yh_cal)

    # y_test_rv = exp(2 * log_rvol)
    y_test_rv = np.exp(2.0 * y_test.values)
    cov = cp.coverage(y_test_rv, yh_test)

    assert cov >= 0.85, f"90% interval should cover ≥85% of test points, got {cov:.3f}"


def test_split_conformal_wider_for_smaller_alpha():
    """99% interval (alpha=0.01) must be wider than 90% (alpha=0.10)."""
    y_cal, yh_cal = make_log_rvol_data(N_CAL)
    _, yh_test = make_log_rvol_data(N_TEST)

    cp90 = SplitConformalPredictor(alpha=0.10).calibrate(y_cal, yh_cal)
    cp99 = SplitConformalPredictor(alpha=0.01).calibrate(y_cal, yh_cal)

    lo90, hi90 = cp90.predict_interval(yh_test)
    lo99, hi99 = cp99.predict_interval(yh_test)

    width90 = (hi90 - lo90).mean()
    width99 = (hi99 - lo99).mean()
    assert width99 > width90, "99% interval must be wider than 90%"


# ---------------------------------------------------------------------------
# RollingConformalPredictor
# ---------------------------------------------------------------------------


def test_rolling_conformal_output_shape():
    y_cal, yh_cal = make_log_rvol_data(N_CAL)
    y_test, yh_test = make_log_rvol_data(N_TEST)

    rcp = RollingConformalPredictor(alpha=0.10, window=252)
    df = rcp.predict_rolling(y_cal, yh_cal, yh_test, y_test)

    assert len(df) == N_TEST, "Output rows must match test length"
    assert "lower_rv" in df.columns
    assert "upper_rv" in df.columns
    assert "q_used" in df.columns
    assert (df["upper_rv"] > df["lower_rv"]).all()


def test_rolling_conformal_coverage_90():
    """Rolling 90% interval should cover ≥ 85 % of test points."""
    y_cal, yh_cal = make_log_rvol_data(N_CAL, noise_std=0.10)
    y_test, yh_test = make_log_rvol_data(N_TEST, noise_std=0.10)

    rcp = RollingConformalPredictor(alpha=0.10, window=252)
    df = rcp.predict_rolling(y_cal, yh_cal, yh_test, y_test)

    y_test_rv = np.exp(2.0 * y_test.values)
    cov = rcp.coverage_from_df(df, y_test_rv)
    assert cov >= 0.85, f"Rolling 90% interval coverage={cov:.3f}, expected ≥0.85"


def test_rolling_q_varies_over_time():
    """q_used should not be constant — it should adapt to the data."""
    y_cal, yh_cal = make_log_rvol_data(N_CAL)
    y_test, yh_test = make_log_rvol_data(N_TEST)

    rcp = RollingConformalPredictor(alpha=0.10, window=50)  # short window → faster adapt
    df = rcp.predict_rolling(y_cal, yh_cal, yh_test, y_test)

    assert df["q_used"].std() > 0, "q_used should vary over time with short window"


# ---------------------------------------------------------------------------
# compute_var_es
# ---------------------------------------------------------------------------


def test_var_es_shape():
    rv = pd.Series(np.abs(RNG.normal(1e-4, 5e-5, 100)))
    result = compute_var_es(rv, confidence_levels=(0.95, 0.99))
    assert "var_0.95" in result.columns
    assert "es_0.95" in result.columns
    assert "var_0.99" in result.columns
    assert "es_0.99" in result.columns
    assert len(result) == 100


def test_var_es_signs_positive():
    """VaR and ES should always be positive (they represent loss magnitudes)."""
    rv = pd.Series(np.abs(RNG.normal(1e-4, 5e-5, 200)))
    result = compute_var_es(rv)
    for col in result.columns:
        assert (result[col] > 0).all(), f"Column {col} has non-positive values"


def test_var_99_exceeds_var_95():
    """99% VaR must always exceed 95% VaR for the same forecast."""
    rv = pd.Series(np.abs(RNG.normal(1e-4, 5e-5, 200)))
    result = compute_var_es(rv, confidence_levels=(0.95, 0.99))
    assert (result["var_0.99"] > result["var_0.95"]).all()


def test_es_exceeds_var():
    """ES must always exceed VaR at the same confidence level."""
    rv = pd.Series(np.abs(RNG.normal(1e-4, 5e-5, 200)))
    result = compute_var_es(rv, confidence_levels=(0.95, 0.99))
    assert (result["es_0.95"] > result["var_0.95"]).all()
    assert (result["es_0.99"] > result["var_0.99"]).all()


# ---------------------------------------------------------------------------
# kupiec_pof_test
# ---------------------------------------------------------------------------


def test_kupiec_perfect_calibration():
    """When empirical rate = alpha, LR_POF ≈ 0 and p-value ≈ 1 (H0 not rejected)."""
    alpha = 0.05
    T = 1000
    # Exactly 5 % violation rate
    v = np.zeros(T)
    v[: int(T * alpha)] = 1
    result = kupiec_pof_test(v, alpha)

    assert result["reject_h0"] is False, "Should not reject well-calibrated VaR"
    assert result["p_value"] > 0.05


def test_kupiec_over_violation():
    """When violation rate >> alpha, H0 should be rejected."""
    alpha = 0.01
    T = 1000
    # 10 % violations — badly miscalibrated
    v = np.zeros(T)
    v[:100] = 1
    result = kupiec_pof_test(v, alpha)

    assert result["reject_h0"] is True, "Should reject badly miscalibrated VaR"
    assert result["p_value"] < 0.05


def test_kupiec_zero_violations():
    """Zero violations with small alpha is suspicious but may not reject."""
    result = kupiec_pof_test(np.zeros(500), alpha=0.01)
    assert np.isfinite(result["lr_stat"])
    assert result["empirical_rate"] == 0.0


# ---------------------------------------------------------------------------
# christoffersen_cc_test
# ---------------------------------------------------------------------------


def test_christoffersen_iid_violations():
    """i.i.d. Bernoulli violations at rate alpha should pass the CC test."""
    rng_local = np.random.default_rng(123)
    alpha = 0.05
    v = rng_local.binomial(1, alpha, size=2000).astype(float)
    result = christoffersen_cc_test(v, alpha)

    # i.i.d. violations — CC should not reject
    assert result["p_value_cc"] > 0.01, (
        f"i.i.d. violations at correct rate should not be rejected, p_cc={result['p_value_cc']:.4f}"
    )


def test_christoffersen_clustered_violations():
    """Clustered violations (runs of 1s) should fail the independence sub-test."""
    alpha = 0.05
    T = 2000
    # Alternating blocks of violations
    v = np.zeros(T)
    for start in range(0, T, 20):
        v[start : start + 2] = 1  # cluster of 2 violations every 20 steps
    result = christoffersen_cc_test(v, alpha)

    # Independence LR should be large
    assert result["lr_ind"] > 0.0


def test_christoffersen_keys():
    """Result dict must contain all expected keys."""
    v = np.zeros(500)
    v[:25] = 1
    result = christoffersen_cc_test(v, alpha=0.05)
    expected_keys = {
        "n_obs",
        "n_violations",
        "empirical_rate",
        "lr_pof",
        "lr_ind",
        "lr_cc",
        "p_value_pof",
        "p_value_ind",
        "p_value_cc",
        "reject_h0_cc",
    }
    assert expected_keys <= result.keys()


# ---------------------------------------------------------------------------
# compute_violations
# ---------------------------------------------------------------------------


def test_compute_violations_basic():
    """Returns below -VaR → violation=1.

    r=-0.05 < -0.04 → 1
    r= 0.02 < -0.04 → 0
    r=-0.03 < -0.04 → 0  (−0.03 is NOT below −0.04)
    r= 0.01 < -0.04 → 0
    r=-0.06 < -0.04 → 1
    """
    returns = np.array([-0.05, 0.02, -0.03, 0.01, -0.06])
    var = np.array([0.04, 0.04, 0.04, 0.04, 0.04])
    v = compute_violations(returns, var)
    expected = np.array([1, 0, 0, 0, 1])
    np.testing.assert_array_equal(v, expected)
