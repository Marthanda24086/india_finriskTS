"""Unit tests for return calculations and QLIKE loss properties."""

import numpy as np
import pandas as pd
import pytest

from indiafints.data.preprocessing import compute_log_returns, compute_qlike


def test_log_returns_additivity():
    """Verify that multi-period log returns equal the sum of 1-period log returns."""
    prices = pd.Series([100.0, 105.0, 103.0, 108.0, 112.0])
    returns = compute_log_returns(prices)

    # Sum of daily returns from index 1 to 4
    sum_returns = returns.dropna().sum()
    total_return = np.log(prices.iloc[-1] / prices.iloc[0])

    assert np.isclose(sum_returns, total_return, atol=1e-10)


def test_log_returns_constant_price():
    """Constant price must produce zero log returns."""
    prices = pd.Series([100.0, 100.0, 100.0, 100.0])
    returns = compute_log_returns(prices).dropna()
    assert (returns == 0.0).all()


def test_log_returns_non_positive_price():
    """Non-positive prices should raise ValueError."""
    prices = pd.Series([100.0, 0.0, 105.0])
    with pytest.raises(ValueError, match="strictly positive"):
        compute_log_returns(prices)


def test_qlike_minimum_at_truth():
    """QLIKE loss should reach its minimum when y_pred == y_true."""
    y_true = np.array([0.04, 0.09, 0.01])
    # Exact prediction
    loss_exact = compute_qlike(y_true, y_true)

    # Perturbed predictions
    loss_over = compute_qlike(y_true, y_true * 1.2)
    loss_under = compute_qlike(y_true, y_true * 0.8)

    assert loss_exact < loss_over
    assert loss_exact < loss_under


def test_qlike_asymmetry():
    """QLIKE penalizes under-forecasting more heavily than equivalent ratio over-forecasting."""
    y_true = np.array([0.04])
    ratio = 2.0

    # Under-forecast by factor of 2 (i.e. pred = y_true / 2)
    pred_under = y_true / ratio
    loss_under = compute_qlike(y_true, pred_under)

    # Over-forecast by factor of 2 (i.e. pred = y_true * 2)
    pred_over = y_true * ratio
    loss_over = compute_qlike(y_true, pred_over)

    # Under-estimating volatility risk carries heavier QLIKE penalty
    assert loss_under > loss_over
