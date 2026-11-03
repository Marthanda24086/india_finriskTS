"""Conformal prediction intervals for realised-volatility forecasts.

Theory
------
See docs/theory/phase7_uncertainty_calibration.md §2 for full derivation.

Key idea
--------
Both predictors:
1. Accept *log-RVOL* predictions (what our models output) and *log-RVOL* actuals.
2. Compute nonconformity scores on the calibration set: s_t = |y_t - ŷ_t|.
3. Form intervals on the log-RVOL scale, then back-transform to *variance* scale
   by squaring and multiplying by the Duan smearing factor:
       RV_lower = exp(2*(ŷ - q))
       RV_upper = exp(2*(ŷ + q))

Usage
-----
    cal = SplitConformalPredictor(alpha=0.10)
    cal.calibrate(y_cal_log_rvol, yhat_cal_log_rvol)
    lo, hi = cal.predict_interval(yhat_test_log_rvol)

    rol = RollingConformalPredictor(alpha=0.10, window=252)
    intervals = rol.predict_rolling(y_cal_log_rvol, yhat_cal_log_rvol,
                                    yhat_test_log_rvol, y_test_log_rvol)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Split Conformal Predictor
# ---------------------------------------------------------------------------


@dataclass
class SplitConformalPredictor:
    """Calibrate once on a held-out split; apply to test.

    Parameters
    ----------
    alpha : float
        Miscoverage level (e.g., 0.10 for 90 % intervals).

    Attributes
    ----------
    q_ : float
        The (1-alpha)-quantile of nonconformity scores on calibration data.
        Set after calling ``calibrate()``.
    n_cal_ : int
        Number of calibration samples used.
    """

    alpha: float = 0.10

    q_: float = field(default=float("nan"), init=False, repr=False)
    n_cal_: int = field(default=0, init=False, repr=False)

    def calibrate(
        self,
        y_cal: pd.Series | np.ndarray,
        yhat_cal: pd.Series | np.ndarray,
    ) -> SplitConformalPredictor:
        """Compute nonconformity scores and store the (1-alpha) quantile.

        Parameters
        ----------
        y_cal    : True log-RVOL values on the calibration set.
        yhat_cal : Model log-RVOL predictions on the calibration set.

        Returns self for method chaining.
        """
        y = np.asarray(y_cal, dtype=float)
        yhat = np.asarray(yhat_cal, dtype=float)

        mask = np.isfinite(y) & np.isfinite(yhat)
        y, yhat = y[mask], yhat[mask]

        scores = np.abs(y - yhat)  # nonconformity scores on log scale
        self.n_cal_ = int(len(scores))
        if self.n_cal_ == 0:
            raise ValueError("No valid (finite) calibration samples found.")

        # Finite-sample correction: use ceil((n+1)*(1-alpha))/n quantile
        n = self.n_cal_
        level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.q_ = float(np.quantile(scores, level))
        return self

    # ------------------------------------------------------------------
    def predict_interval(
        self,
        yhat_test: pd.Series | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) bounds on the *variance* scale.

        Parameters
        ----------
        yhat_test : Model log-RVOL predictions on the test set.

        Returns
        -------
        lower, upper : arrays of shape (n_test,) on variance scale (RV = RVOL²).
        """
        if np.isnan(self.q_):
            raise RuntimeError("Call calibrate() before predict_interval().")

        yhat = np.asarray(yhat_test, dtype=float)
        lo_log = yhat - self.q_
        hi_log = yhat + self.q_

        # Back-transform: RV = exp(2 * log_rvol)
        lower = np.exp(2.0 * lo_log)
        upper = np.exp(2.0 * hi_log)
        return lower, upper

    # ------------------------------------------------------------------
    def coverage(
        self,
        y_test: pd.Series | np.ndarray,
        yhat_test: pd.Series | np.ndarray,
    ) -> float:
        """Empirical coverage fraction on test data.

        Parameters
        ----------
        y_test    : True *variance* (RV) values on the test set.
        yhat_test : Model log-RVOL predictions on the test set.

        Returns
        -------
        float in [0, 1].
        """
        y_rv = np.asarray(y_test, dtype=float)
        lower, upper = self.predict_interval(yhat_test)
        mask = np.isfinite(y_rv) & np.isfinite(lower) & np.isfinite(upper)
        covered = (y_rv[mask] >= lower[mask]) & (y_rv[mask] <= upper[mask])
        return float(covered.mean()) if mask.any() else float("nan")


# ---------------------------------------------------------------------------
# Rolling Conformal Predictor
# ---------------------------------------------------------------------------


@dataclass
class RollingConformalPredictor:
    """Rolling-window conformal predictor (approximate Adaptive Conformal Inference).

    Re-calibrates the nonconformity quantile using the most recent ``window``
    observations, providing better adaptation to distribution shifts (regimes).

    Parameters
    ----------
    alpha  : Miscoverage level (e.g., 0.10 for 90 % intervals).
    window : Number of past nonconformity scores used in each re-calibration step.
             Default 252 ≈ 1 trading year.
    """

    alpha: float = 0.10
    window: int = 252

    def predict_rolling(
        self,
        y_cal: pd.Series | np.ndarray,
        yhat_cal: pd.Series | np.ndarray,
        yhat_test: pd.Series | np.ndarray,
        y_test: pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Produce rolling prediction intervals over the test set.

        The calibration residuals seed the rolling window.  At each test
        step t the quantile is re-estimated from the *window* most recent
        nonconformity scores (calibration + any already-seen test scores if
        y_test is supplied; otherwise only calibration scores are used until
        the window is full).

        Parameters
        ----------
        y_cal    : True log-RVOL on calibration period.
        yhat_cal : Predicted log-RVOL on calibration period.
        yhat_test: Predicted log-RVOL on test period.
        y_test   : (Optional) True log-RVOL on test period — used to update
                   the rolling window so quantiles adapt over the test horizon.
                   If None, calibration scores only are used (split-like but
                   with rolling window length cap).

        Returns
        -------
        DataFrame with columns [lower_rv, upper_rv, q_used, covered]
        (covered column only filled when y_test is supplied as variance).
        """
        y_c = np.asarray(y_cal, dtype=float)
        yh_c = np.asarray(yhat_cal, dtype=float)
        yh_t = np.asarray(yhat_test, dtype=float)

        # Calibration nonconformity scores (log-RVOL residuals)
        mask_c = np.isfinite(y_c) & np.isfinite(yh_c)
        cal_scores = np.abs(y_c[mask_c] - yh_c[mask_c])

        # Initialise rolling buffer with calibration scores (most recent `window`)
        buffer = list(cal_scores[-self.window :])

        results = []
        n_test = len(yh_t)

        for i in range(n_test):
            n_buf = len(buffer)
            level = min(np.ceil((n_buf + 1) * (1.0 - self.alpha)) / n_buf, 1.0)
            q = float(np.quantile(buffer, level))

            lo_rv = float(np.exp(2.0 * (yh_t[i] - q)))
            hi_rv = float(np.exp(2.0 * (yh_t[i] + q)))
            results.append({"lower_rv": lo_rv, "upper_rv": hi_rv, "q_used": q})

            # Update buffer with realized test score (if available)
            if y_test is not None:
                y_t_arr = np.asarray(y_test, dtype=float)
                if i < len(y_t_arr) and np.isfinite(y_t_arr[i]) and np.isfinite(yh_t[i]):
                    new_score = abs(y_t_arr[i] - yh_t[i])
                    buffer.append(new_score)
                    if len(buffer) > self.window:
                        buffer.pop(0)

        df = pd.DataFrame(results)

        # Attach index if yhat_test is a pd.Series with DatetimeIndex
        if isinstance(yhat_test, pd.Series):
            df.index = yhat_test.index

        return df

    # ------------------------------------------------------------------
    def coverage_from_df(
        self,
        df: pd.DataFrame,
        y_test_rv: pd.Series | np.ndarray,
    ) -> float:
        """Compute empirical coverage given the output of predict_rolling().

        Parameters
        ----------
        df        : DataFrame returned by predict_rolling().
        y_test_rv : True *variance* (RV) values on the test period.

        Returns
        -------
        float in [0, 1].
        """
        y_rv = np.asarray(y_test_rv, dtype=float)
        lo = df["lower_rv"].values
        hi = df["upper_rv"].values
        n = min(len(y_rv), len(lo))
        y_rv, lo, hi = y_rv[:n], lo[:n], hi[:n]
        mask = np.isfinite(y_rv) & np.isfinite(lo) & np.isfinite(hi)
        covered = (y_rv[mask] >= lo[mask]) & (y_rv[mask] <= hi[mask])
        return float(covered.mean()) if mask.any() else float("nan")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def coverage_by_regime(
    lower_rv: np.ndarray,
    upper_rv: np.ndarray,
    y_test_rv: np.ndarray,
    regime_labels: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Compute empirical coverage per regime label.

    Parameters
    ----------
    lower_rv, upper_rv : Interval bounds on variance scale.
    y_test_rv          : True realised variance.
    regime_labels      : Integer or string labels per test observation.

    Returns
    -------
    Dict mapping regime label -> empirical coverage fraction.
    """
    labels = np.asarray(regime_labels)
    y_rv = np.asarray(y_test_rv, dtype=float)
    n = min(len(y_rv), len(lower_rv), len(labels))
    y_rv, lo, hi, lbl = y_rv[:n], lower_rv[:n], upper_rv[:n], labels[:n]

    result: dict[str, float] = {}
    for regime in np.unique(lbl):
        mask = (lbl == regime) & np.isfinite(y_rv) & np.isfinite(lo) & np.isfinite(hi)
        if not mask.any():
            result[str(regime)] = float("nan")
            continue
        covered = (y_rv[mask] >= lo[mask]) & (y_rv[mask] <= hi[mask])
        result[str(regime)] = float(covered.mean())
    return result


CoverageMode = Literal["split", "rolling"]
