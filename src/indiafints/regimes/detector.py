"""Ex-ante market regime detector calibrated strictly on training history."""

from typing import Any

import pandas as pd


class RegimeDetector:
    """Ex-ante regime classifier based on implied volatility and trailing drawdown.

    Thresholds are strictly fit on the training partition (Rule R4 & R5).
    Regimes:
    - calm: Low volatility, steady markets
    - normal: Average volatility and drift
    - turbulent: High volatility spike or severe drawdown
    """

    def __init__(
        self, q_low: float = 0.333, q_high: float = 0.667, dd_threshold: float = -0.10
    ) -> None:
        self.q_low = q_low
        self.q_high = q_high
        self.dd_threshold = dd_threshold

        self.vix_low_threshold: float | None = None
        self.vix_high_threshold: float | None = None

    def fit(
        self, train_vix: pd.Series, train_drawdown: pd.Series | None = None
    ) -> "RegimeDetector":
        """Fit quantile thresholds strictly on training partition."""
        clean_vix = train_vix.dropna()
        self.vix_low_threshold = float(clean_vix.quantile(self.q_low))
        self.vix_high_threshold = float(clean_vix.quantile(self.q_high))
        return self

    def classify(self, vix: pd.Series, drawdown: pd.Series | None = None) -> pd.Series:
        """Classify each day t into an ex-ante regime label.

        Returns:
            pd.Series of strings: ['calm', 'normal', 'turbulent']
        """
        if self.vix_low_threshold is None or self.vix_high_threshold is None:
            raise ValueError("RegimeDetector must be fit on training data before classifying.")

        regimes = pd.Series("normal", index=vix.index, name="regime")

        # Calm condition
        calm_mask = vix < self.vix_low_threshold
        regimes[calm_mask] = "calm"

        # Turbulent condition: high VIX or severe trailing drawdown
        turbulent_mask = vix >= self.vix_high_threshold
        if drawdown is not None:
            turbulent_mask = turbulent_mask | (drawdown < self.dd_threshold)

        regimes[turbulent_mask] = "turbulent"
        return regimes

    def get_params(self) -> dict[str, Any]:
        return {
            "vix_low_threshold": self.vix_low_threshold,
            "vix_high_threshold": self.vix_high_threshold,
            "dd_threshold": self.dd_threshold,
        }
