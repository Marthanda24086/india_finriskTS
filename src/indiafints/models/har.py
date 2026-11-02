"""Heterogeneous Autoregressive model of Realised Volatility (HAR-RV, Corsi 2009)."""

from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from indiafints.models.base import VolatilityModel


class HarRvModel(VolatilityModel):
    """Corsi (2009) HAR-RV model on daily proxy returns.

    Supports:
    - mode="log": Models log(RVOL) with Duan's (1983) smearing bias correction (Recommended)
    - mode="variance": Models RV directly with linear OLS
    """

    def __init__(
        self,
        mode: Literal["log", "variance"] = "log",
        epsilon: float = 1e-8,
    ) -> None:
        self.mode = mode
        self.epsilon = epsilon
        self.model_res: sm.regression.linear_model.RegressionResultsWrapper | None = None
        self.smearing_factor: float = 1.0
        self.params: dict[str, float] = {}

    def _extract_har_features(self, returns: pd.Series) -> pd.DataFrame:
        """Extract daily, weekly (5d), and monthly (22d) realised variance components."""
        rv_d = returns**2
        rv_w = rv_d.rolling(5, min_periods=1).mean()
        rv_m = rv_d.rolling(22, min_periods=1).mean()

        if self.mode == "log":
            # Protect against log(0)
            X = pd.DataFrame(
                {
                    "rv_d": np.log(np.maximum(rv_d, self.epsilon)),
                    "rv_w": np.log(np.maximum(rv_w, self.epsilon)),
                    "rv_m": np.log(np.maximum(rv_m, self.epsilon)),
                },
                index=returns.index,
            )
        else:
            X = pd.DataFrame(
                {
                    "rv_d": rv_d,
                    "rv_w": rv_w,
                    "rv_m": rv_m,
                },
                index=returns.index,
            )
        return X

    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> "HarRvModel":
        """Fit HAR-RV model using OLS on training data.

        If X is a Series of returns, extracts HAR components automatically.
        If X is a DataFrame, looks for columns ['rv_d', 'rv_w', 'rv_m'] or extracts from first column.
        """
        if isinstance(X, pd.Series):
            X_feats = self._extract_har_features(X)
        elif isinstance(X, pd.DataFrame) and all(c in X.columns for c in ["rv_d", "rv_w", "rv_m"]):
            X_feats = X[["rv_d", "rv_w", "rv_m"]]
        elif isinstance(X, pd.DataFrame) and "ret_lag0" in X.columns:
            X_feats = self._extract_har_features(X["ret_lag0"])
        else:
            first_col = X.iloc[:, 0]
            X_feats = self._extract_har_features(first_col)

        # Align with target
        df_fit = pd.concat([X_feats, y.rename("target")], axis=1).dropna()
        X_clean = df_fit[["rv_d", "rv_w", "rv_m"]]
        y_clean = df_fit["target"]

        X_with_const = sm.add_constant(X_clean, has_constant="add")
        self.model_res = sm.OLS(y_clean, X_with_const).fit()

        self.params = {
            "const": float(self.model_res.params["const"]),
            "beta_d": float(self.model_res.params["rv_d"]),
            "beta_w": float(self.model_res.params["rv_w"]),
            "beta_m": float(self.model_res.params["rv_m"]),
            "r2": float(self.model_res.rsquared),
        }

        # Calculate Duan's smearing factor if predicting log(RVOL)
        if self.mode == "log":
            residuals = self.model_res.resid
            # y is log(RVOL) = 0.5 * ln(RV), so RV = exp(2y)
            # Duan smearing factor = (1/N) * sum(exp(2 * resid))
            self.smearing_factor = float(np.mean(np.exp(2.0 * residuals)))
            self.params["smearing_factor"] = self.smearing_factor

        return self

    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        """Predict 5-day variance on variance scale."""
        if self.model_res is None:
            raise ValueError("Model must be fit before making predictions.")

        if isinstance(X, pd.Series):
            X_feats = self._extract_har_features(X)
        elif isinstance(X, pd.DataFrame) and all(c in X.columns for c in ["rv_d", "rv_w", "rv_m"]):
            X_feats = X[["rv_d", "rv_w", "rv_m"]]
        elif isinstance(X, pd.DataFrame) and "ret_lag0" in X.columns:
            X_feats = self._extract_har_features(X["ret_lag0"])
        else:
            first_col = X.iloc[:, 0]
            X_feats = self._extract_har_features(first_col)

        X_with_const = sm.add_constant(X_feats, has_constant="add")
        preds = self.model_res.predict(X_with_const)

        if self.mode == "log":
            # preds is log(RVOL); back-transform to variance with smearing correction
            var_preds = np.exp(2.0 * preds.values) * self.smearing_factor
        else:
            var_preds = preds.values

        # Strict positivity floor
        return np.maximum(var_preds, self.epsilon)

    def get_params(self) -> dict[str, Any]:
        return self.params
