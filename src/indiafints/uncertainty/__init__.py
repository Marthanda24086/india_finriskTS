"""Uncertainty quantification for volatility forecasts.

Exposes:
    SplitConformalPredictor  — calibrate once on a held-out split
    RollingConformalPredictor — recalibrate with a rolling window (approx. ACI)
"""

from indiafints.uncertainty.conformal import RollingConformalPredictor, SplitConformalPredictor
from indiafints.uncertainty.risk_metrics import (
    christoffersen_cc_test,
    compute_var_es,
    kupiec_pof_test,
)

__all__ = [
    "SplitConformalPredictor",
    "RollingConformalPredictor",
    "compute_var_es",
    "kupiec_pof_test",
    "christoffersen_cc_test",
]
