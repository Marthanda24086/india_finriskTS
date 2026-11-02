"""Target calculation modules for IndiaFinTS-Risk."""

from indiafints.targets.realised_volatility import (
    compute_garman_klass_variance,
    compute_parkinson_variance,
    compute_realised_variance,
    compute_target_dataset,
)

__all__ = [
    "compute_realised_variance",
    "compute_parkinson_variance",
    "compute_garman_klass_variance",
    "compute_target_dataset",
]
