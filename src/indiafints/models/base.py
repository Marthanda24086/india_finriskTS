"""Abstract base interface for all volatility forecasting models."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class VolatilityModel(ABC):
    """Abstract interface for all volatility forecasting models in IndiaFinTS-Risk."""

    @abstractmethod
    def fit(self, X: pd.DataFrame | pd.Series, y: pd.Series) -> "VolatilityModel":
        """Fit the model on training data.

        Args:
            X: Features or return series.
            y: Target 5-day variance or log volatility.
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        """Predict 5-day cumulative variance on variance scale.

        Returns:
            1D array of 5-day variance predictions RV_{t, t+5} (strictly positive).
        """
        pass

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return fitted model parameters and diagnostics."""
        pass
