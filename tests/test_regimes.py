"""Unit tests for market regime detection and conditional evaluation."""

import numpy as np
import pandas as pd

from indiafints.regimes.detector import RegimeDetector
from indiafints.regimes.evaluation import evaluate_regimes


def test_regime_detector():
    dates = pd.date_range("2015-01-01", periods=100, freq="B")
    train_vix = pd.Series(np.linspace(10, 40, 100), index=dates)

    detector = RegimeDetector(q_low=0.333, q_high=0.667)
    detector.fit(train_vix)

    params = detector.get_params()
    assert params["vix_low_threshold"] is not None
    assert params["vix_high_threshold"] is not None
    assert params["vix_low_threshold"] < params["vix_high_threshold"]

    # Classify test series
    test_vix = pd.Series([12.0, 25.0, 38.0], index=pd.date_range("2020-01-01", periods=3))
    regimes = detector.classify(test_vix)

    assert regimes.iloc[0] == "calm"
    assert regimes.iloc[1] == "normal"
    assert regimes.iloc[2] == "turbulent"


def test_evaluate_regimes():
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    y_true = pd.Series([0.001, 0.0012, 0.002, 0.0025, 0.008, 0.009], index=dates)
    regimes = pd.Series(["calm", "calm", "normal", "normal", "turbulent", "turbulent"], index=dates)

    # Model A is better in calm, Model B is better in turbulent
    preds_a = np.array(
        [0.001, 0.0012, 0.002, 0.0025, 0.003, 0.003]
    )  # Severely underestimates turbulent
    preds_b = np.array(
        [0.003, 0.003, 0.0025, 0.0025, 0.008, 0.009]
    )  # Accurate in turbulent, over in calm

    res = evaluate_regimes({"Model_A": preds_a, "Model_B": preds_b}, y_true, regimes)

    assert "calm" in res["regime_rankings"]
    assert "turbulent" in res["regime_rankings"]
    # Model A should rank #1 in Calm, Model B should rank #1 in Turbulent
    assert res["regime_rankings"]["calm"][0] == "Model_A"
    assert res["regime_rankings"]["turbulent"][0] == "Model_B"
    assert res["h5_supported"] is True
