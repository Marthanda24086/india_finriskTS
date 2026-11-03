"""Feature-based machine learning volatility models (Ridge, Lasso, ElasticNet, LightGBM, RF).

sklearn and lightgbm are imported lazily inside __init__ to avoid SmartAppControl
DLL-load failures on Windows when the module is imported at collection time by pytest.
"""

from typing import Any, Literal

import numpy as np
import pandas as pd

from indiafints.models.base import VolatilityModel


class LinearVolatilityModel(VolatilityModel):
    """Regularized linear models (Ridge, Lasso, ElasticNet) predicting log(RVOL) with smearing correction."""

    def __init__(
        self,
        model_type: Literal["ridge", "lasso", "elasticnet"] = "ridge",
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        random_state: int = 42,
        epsilon: float = 1e-8,
    ) -> None:
        self.model_type = model_type.lower()
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.random_state = random_state
        self.epsilon = epsilon

        # Lazy imports to avoid SmartAppControl DLL-load failures on Windows
        from sklearn.linear_model import ElasticNet, Lasso, Ridge  # noqa: PLC0415

        if self.model_type == "ridge":
            self.model = Ridge(alpha=self.alpha, random_state=self.random_state)
        elif self.model_type == "lasso":
            self.model = Lasso(alpha=self.alpha, random_state=self.random_state, max_iter=2000)
        elif self.model_type == "elasticnet":
            self.model = ElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                random_state=self.random_state,
                max_iter=2000,
            )
        else:
            raise ValueError(f"Unknown linear model type: {model_type}")

        self.smearing_factor: float = 1.0
        self.feature_names: list[str] = []
        self.coefficients: dict[str, float] = {}

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> "LinearVolatilityModel":
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        self.feature_names = list(X_df.columns)
        clean_df = pd.concat([X_df, y.rename("target")], axis=1).dropna()
        X_clean = clean_df[self.feature_names]
        y_clean = clean_df["target"]

        self.model.fit(X_clean, y_clean)

        # In-sample residuals for Duan's smearing factor
        in_sample_preds = self.model.predict(X_clean)
        residuals = y_clean.values - in_sample_preds
        self.smearing_factor = float(np.mean(np.exp(2.0 * residuals)))

        self.coefficients = dict(zip(self.feature_names, self.model.coef_, strict=False))
        return self

    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        # Handle any feature alignment
        X_df = X_df[self.feature_names]
        log_preds = self.model.predict(X_df)

        # Back-transform to variance scale with smearing correction
        var_preds = np.exp(2.0 * log_preds) * self.smearing_factor
        return np.maximum(var_preds, self.epsilon)

    def get_params(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "smearing_factor": self.smearing_factor,
            "intercept": float(self.model.intercept_),
            "coefficients": self.coefficients,
        }


class TreeVolatilityModel(VolatilityModel):
    """Tree ensemble models (LightGBM, Random Forest) predicting log(RVOL) with smearing correction."""

    def __init__(
        self,
        model_type: Literal["lightgbm", "random_forest"] = "lightgbm",
        n_estimators: int = 200,
        learning_rate: float = 0.03,
        max_depth: int = 4,
        num_leaves: int = 15,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        epsilon: float = 1e-8,
    ) -> None:
        self.model_type = model_type.lower()
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.epsilon = epsilon

        # Lazy imports to avoid SmartAppControl DLL-load failures on Windows
        import lightgbm as lgb  # noqa: PLC0415
        from sklearn.ensemble import RandomForestRegressor  # noqa: PLC0415

        if self.model_type == "lightgbm":
            self.model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                verbosity=-1,
            )
        elif self.model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                max_features=self.colsample_bytree,
                random_state=self.random_state,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown tree model type: {model_type}")

        self.smearing_factor: float = 1.0
        self.feature_names: list[str] = []
        self.feature_importances: dict[str, float] = {}

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> "TreeVolatilityModel":
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        self.feature_names = list(X_df.columns)
        clean_df = pd.concat([X_df, y.rename("target")], axis=1).dropna()
        X_clean = clean_df[self.feature_names]
        y_clean = clean_df["target"]

        self.model.fit(X_clean, y_clean)

        # In-sample residuals for Duan's smearing factor
        in_sample_preds = self.model.predict(X_clean)
        residuals = y_clean.values - in_sample_preds
        self.smearing_factor = float(np.mean(np.exp(2.0 * residuals)))

        # Feature importances
        importances = getattr(self.model, "feature_importances_", None)
        if importances is not None:
            self.feature_importances = dict(
                zip(self.feature_names, [float(v) for v in importances], strict=False)
            )

        return self

    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        if isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = X.copy()

        X_df = X_df[self.feature_names]
        log_preds = self.model.predict(X_df)

        var_preds = np.exp(2.0 * log_preds) * self.smearing_factor
        return np.maximum(var_preds, self.epsilon)

    def get_params(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "n_estimators": self.n_estimators,
            "smearing_factor": self.smearing_factor,
            "feature_importances": self.feature_importances,
        }
