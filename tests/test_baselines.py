"""Unit tests for econometric baseline models and evaluation routines."""

import numpy as np
import pandas as pd

from indiafints.models.evaluation import diebold_mariano_test, evaluate_forecasts
from indiafints.models.garch import GarchBaselineModel, GJRGarchModel
from indiafints.models.har import HarRvModel


def generate_synthetic_returns(n: int = 500) -> pd.Series:
    np.random.seed(42)
    # Generate GARCH-like clustered return series
    rets = np.zeros(n)
    sigma2 = np.zeros(n)
    sigma2[0] = 0.0002
    for t in range(1, n):
        sigma2[t] = 0.00001 + 0.1 * (rets[t - 1] ** 2) + 0.85 * sigma2[t - 1]
        rets[t] = np.random.normal(0, np.sqrt(sigma2[t]))

    dates = pd.date_range("2015-01-01", periods=n, freq="B")
    return pd.Series(rets, index=dates)


def test_har_model_variance_mode():
    rets = generate_synthetic_returns(300)
    # Synthetic 5-day variance target
    y = (rets**2).rolling(5).sum().shift(-5).dropna()
    X = rets.loc[y.index]

    model = HarRvModel(mode="variance")
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert "beta_d" in params
    assert "r2" in params


def test_har_model_log_mode_smearing():
    rets = generate_synthetic_returns(300)
    rv_5d = (rets**2).rolling(5).sum().shift(-5).dropna()
    # Log-volatility target log(RVOL) = 0.5 * ln(RV)
    y_log = 0.5 * np.log(rv_5d)
    X = rets.loc[y_log.index]

    model = HarRvModel(mode="log")
    model.fit(X, y_log)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    # By Jensen's inequality, E[exp(2e)] >= exp(2*E[e]) = exp(0) = 1.0
    assert params["smearing_factor"] >= 0.99


def test_garch_baseline():
    rets = generate_synthetic_returns(250)
    model = GarchBaselineModel(model_type="GARCH", dist="StudentsT", p=1, q=1, horizon=5)
    model.fit(rets)
    preds = model.predict(rets)

    assert len(preds) == len(rets)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["model_type"] == "GARCH"
    assert "params" in params


def test_egarch_baseline():
    rets = generate_synthetic_returns(250)
    model = GarchBaselineModel(model_type="EGARCH", dist="StudentsT", p=1, q=1, horizon=5)
    model.fit(rets)
    preds = model.predict(rets)

    assert len(preds) == len(rets)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["model_type"] == "EGARCH"


def test_gjr_garch_baseline():
    rets = generate_synthetic_returns(250)
    model = GJRGarchModel(dist="StudentsT", p=1, q=1, horizon=5)
    model.fit(rets)
    preds = model.predict(rets)

    assert len(preds) == len(rets)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["model_type"] == "GJR-GARCH"
    assert "gamma[1]" in params["params"]


def test_evaluate_forecasts():
    y_true = np.array([0.001, 0.002, 0.0015, 0.003])
    y_pred = np.array([0.0012, 0.0019, 0.0014, 0.0028])

    metrics = evaluate_forecasts(y_true, y_pred)
    assert "qlike" in metrics
    assert "mse_var" in metrics
    assert "mae_vol" in metrics
    assert "rmse_vol" in metrics
    assert isinstance(metrics["qlike"], float)
    assert metrics["mse_var"] >= 0


def test_diebold_mariano_identical():
    y_true = np.array([0.001, 0.002, 0.0015, 0.003, 0.002, 0.0025, 0.0018])
    y_pred = np.array([0.0011, 0.0019, 0.0016, 0.0029, 0.0021, 0.0024, 0.0019])

    dm_stat, p_val = diebold_mariano_test(y_true, y_pred, y_pred, loss="qlike", h=5)
    assert np.isclose(dm_stat, 0.0, atol=1e-10)
    assert np.isclose(p_val, 1.0, atol=1e-10)
