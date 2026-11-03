"""VaR, Expected Shortfall, and backtests (Kupiec POF, Christoffersen CC).

Theory
------
See docs/theory/phase7_uncertainty_calibration.md §3.

Key assumptions
---------------
* We assume Gaussian daily returns with zero mean (standard Basel short-horizon
  convention) and variance derived from the 5-day RV forecast scaled to 1 day:
      σ²_daily = RV_5d / 5
* The 1-day log-return series of NIFTY 50 is used for violation counting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# VaR and ES computation
# ---------------------------------------------------------------------------


def compute_var_es(
    rv_5d_forecast: pd.Series | np.ndarray,
    confidence_levels: tuple[float, ...] = (0.95, 0.99),
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Convert 5-day realised-variance forecasts to 1-day VaR and ES.

    Parameters
    ----------
    rv_5d_forecast     : 5-day realised-variance forecasts (non-annualised).
    confidence_levels  : Tuple of confidence levels (e.g., 0.95 for 95 % VaR).
    trading_days_per_year : Used only for annualisation if needed (default 252).

    Returns
    -------
    DataFrame with columns ``var_{cl}`` and ``es_{cl}`` for each confidence level.
    Index matches ``rv_5d_forecast`` if it is a pd.Series.

    Notes
    -----
    VaR  = σ_daily · z_p   (left tail → positive number representing loss)
    ES   = σ_daily · φ(z_p) / (1-p)
    where z_p = Φ^{-1}(1-p) is the (1-p)-quantile of N(0,1)
    and φ is the standard normal PDF.
    """
    rv = np.asarray(rv_5d_forecast, dtype=float)
    # Scale 5-day RV to 1-day variance
    sigma_daily = np.sqrt(np.maximum(rv / 5.0, 1e-12))

    rows: dict[str, np.ndarray] = {}
    for cl in confidence_levels:
        p_tail = 1.0 - cl  # e.g., 0.05 for 95% VaR
        z = float(stats.norm.ppf(cl))  # e.g., 1.645 for 95%
        phi_z = float(stats.norm.pdf(z))

        rows[f"var_{cl:.2f}"] = sigma_daily * z
        rows[f"es_{cl:.2f}"] = sigma_daily * phi_z / p_tail

    df = pd.DataFrame(rows)
    if isinstance(rv_5d_forecast, pd.Series):
        df.index = rv_5d_forecast.index
    return df


# ---------------------------------------------------------------------------
# Kupiec POF test
# ---------------------------------------------------------------------------


def kupiec_pof_test(
    violations: np.ndarray | pd.Series,
    alpha: float,
) -> dict[str, float]:
    """Kupiec (1995) Proportion of Failures likelihood-ratio test.

    Parameters
    ----------
    violations : Binary array — 1 if actual return < -VaR (violation), 0 otherwise.
    alpha      : Nominal tail probability (e.g., 0.01 for 1 % VaR).

    Returns
    -------
    dict with keys:
        n_obs         : total observations
        n_violations  : observed violation count
        empirical_rate: x / T
        lr_stat       : LR_POF statistic
        p_value       : p-value (chi²(1))
        reject_h0     : bool — reject H₀ (well-calibrated) at 5 % level
    """
    v = np.asarray(violations, dtype=float)
    v = v[np.isfinite(v)]
    T = int(len(v))
    x = int(v.sum())

    if T == 0:
        return {
            "n_obs": 0,
            "n_violations": 0,
            "empirical_rate": float("nan"),
            "lr_stat": float("nan"),
            "p_value": float("nan"),
            "reject_h0": False,
        }

    p_hat = x / T  # empirical failure rate

    # Numerical guard: avoid log(0)
    eps = 1e-12
    p_hat_c = np.clip(p_hat, eps, 1.0 - eps)
    alpha_c = np.clip(alpha, eps, 1.0 - eps)

    lr = 2.0 * (x * np.log(p_hat_c / alpha_c) + (T - x) * np.log((1.0 - p_hat_c) / (1.0 - alpha_c)))
    lr = max(lr, 0.0)  # can be tiny negative due to floating point

    p_val = float(1.0 - stats.chi2.cdf(lr, df=1))

    return {
        "n_obs": T,
        "n_violations": x,
        "empirical_rate": float(p_hat),
        "lr_stat": float(lr),
        "p_value": p_val,
        "reject_h0": bool(p_val < 0.05),
    }


# ---------------------------------------------------------------------------
# Christoffersen CC test
# ---------------------------------------------------------------------------


def christoffersen_cc_test(
    violations: np.ndarray | pd.Series,
    alpha: float,
) -> dict[str, float]:
    """Christoffersen (1998) Conditional Coverage likelihood-ratio test.

    Jointly tests unconditional coverage (H₀: p_hat = alpha) and serial
    independence of violations.

    Parameters
    ----------
    violations : Binary array — 1 if violation, 0 otherwise (time-ordered).
    alpha      : Nominal tail probability.

    Returns
    -------
    dict with keys:
        n_obs          : total observations
        n_violations   : observed violation count
        empirical_rate : x / T
        lr_pof         : Kupiec LR_POF statistic
        lr_ind         : Independence LR statistic
        lr_cc          : CC statistic = lr_pof + lr_ind
        p_value_pof    : p-value for LR_POF (chi²(1))
        p_value_ind    : p-value for LR_ind (chi²(1))
        p_value_cc     : p-value for LR_CC  (chi²(2))
        reject_h0_cc   : bool — reject joint H₀ at 5 % level
    """
    v = np.asarray(violations, dtype=float)
    v = v[np.isfinite(v)]

    pof = kupiec_pof_test(v, alpha)

    # Transition counts
    # n_ij = # times state transitions from i to j
    n00 = int(((v[:-1] == 0) & (v[1:] == 0)).sum())
    n01 = int(((v[:-1] == 0) & (v[1:] == 1)).sum())
    n10 = int(((v[:-1] == 1) & (v[1:] == 0)).sum())
    n11 = int(((v[:-1] == 1) & (v[1:] == 1)).sum())

    eps = 1e-12
    pi_01 = n01 / max(n00 + n01, 1)  # P(violation | no prior violation)
    pi_11 = n11 / max(n10 + n11, 1)  # P(violation | prior violation)
    pi_hat = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)  # pooled

    # Independence LR: H0 is pi_01 == pi_11 == pi_hat
    def safe_log(x: float) -> float:
        return np.log(max(x, eps))

    lr_ind = 2.0 * (
        n00 * safe_log(1.0 - pi_01)
        + n01 * safe_log(pi_01)
        + n10 * safe_log(1.0 - pi_11)
        + n11 * safe_log(pi_11)
        - (n00 + n10) * safe_log(1.0 - pi_hat)
        - (n01 + n11) * safe_log(pi_hat)
    )
    lr_ind = max(lr_ind, 0.0)

    lr_cc = pof["lr_stat"] + lr_ind
    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    return {
        "n_obs": pof["n_obs"],
        "n_violations": pof["n_violations"],
        "empirical_rate": pof["empirical_rate"],
        "lr_pof": pof["lr_stat"],
        "lr_ind": float(lr_ind),
        "lr_cc": float(lr_cc),
        "p_value_pof": pof["p_value"],
        "p_value_ind": p_ind,
        "p_value_cc": p_cc,
        "reject_h0_cc": bool(p_cc < 0.05),
    }


# ---------------------------------------------------------------------------
# Helper: build violation series from returns and VaR forecasts
# ---------------------------------------------------------------------------


def compute_violations(
    returns: pd.Series | np.ndarray,
    var_forecasts: pd.Series | np.ndarray,
) -> np.ndarray:
    """Return binary array: 1 where return < -VaR (a VaR breach).

    Parameters
    ----------
    returns      : 1-day log-returns (aligned with var_forecasts).
    var_forecasts: 1-day VaR values (positive numbers representing loss threshold).

    Returns
    -------
    np.ndarray of 0/1 integers, shape (n,).
    """
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_forecasts, dtype=float)
    n = min(len(r), len(v))
    return (r[:n] < -v[:n]).astype(int)
