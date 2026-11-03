"""Unit tests for feature-based ML models (Ridge, Lasso, ElasticNet, LightGBM, RF).

LightGBM and Random-Forest tests require sklearn.ensemble which may be blocked
by Windows SmartAppControl on non-standard venv locations.  They are auto-skipped
via the ``require_sklearn_ensemble`` fixture when that happens.
"""

import numpy as np
import pandas as pd


def generate_synthetic_data(n: int = 200, n_features: int = 10) -> tuple[pd.DataFrame, pd.Series]:
    np.random.seed(42)
    X_mat = np.random.normal(0, 1, size=(n, n_features))
    cols = [f"feat_{i}" for i in range(n_features)]
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    X = pd.DataFrame(X_mat, index=dates, columns=cols)

    # True latent log-volatility
    true_log_vol = -2.5 + 0.3 * X["feat_0"] - 0.2 * X["feat_1"] + np.random.normal(0, 0.1, size=n)
    y = pd.Series(true_log_vol, index=dates, name="log_rvol")
    return X, y


def test_ridge_fit_and_predict():
    from indiafints.models.ml_models import LinearVolatilityModel

    X, y = generate_synthetic_data()
    model = LinearVolatilityModel(model_type="ridge", alpha=1.0)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert "coefficients" in params
    assert len(params["coefficients"]) == 10
    assert params["smearing_factor"] >= 0.99


def test_lasso_sparsity():
    from indiafints.models.ml_models import LinearVolatilityModel

    X, y = generate_synthetic_data()
    # High alpha should force sparsity
    model = LinearVolatilityModel(model_type="lasso", alpha=0.5)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    coefs = list(params["coefficients"].values())
    # At least some coefficients should be 0.0
    zero_coefs = sum(c == 0.0 for c in coefs)
    assert zero_coefs > 0


def test_elasticnet():
    from indiafints.models.ml_models import LinearVolatilityModel

    X, y = generate_synthetic_data()
    model = LinearVolatilityModel(model_type="elasticnet", alpha=0.1, l1_ratio=0.5)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()


def test_lightgbm_fit_and_predict(require_sklearn_ensemble):  # noqa: ARG001
    from indiafints.models.ml_models import TreeVolatilityModel

    X, y = generate_synthetic_data()
    model = TreeVolatilityModel(model_type="lightgbm", n_estimators=50, max_depth=3)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert "feature_importances" in params
    assert len(params["feature_importances"]) == 10


def test_random_forest(require_sklearn_ensemble):  # noqa: ARG001
    from indiafints.models.ml_models import TreeVolatilityModel

    X, y = generate_synthetic_data()
    model = TreeVolatilityModel(model_type="random_forest", n_estimators=30, max_depth=3)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert "feature_importances" in params
