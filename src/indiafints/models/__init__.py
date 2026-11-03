"""Econometric and statistical baseline volatility models."""

from indiafints.models.base import VolatilityModel
from indiafints.models.evaluation import diebold_mariano_test, evaluate_forecasts
from indiafints.models.garch import GarchBaselineModel, GJRGarchModel
from indiafints.models.har import HarRvModel

# Lazy/conditional exports for ML and Deep models to ensure modularity
__all__ = [
    "VolatilityModel",
    "HarRvModel",
    "GarchBaselineModel",
    "GJRGarchModel",
    "evaluate_forecasts",
    "diebold_mariano_test",
    "LinearVolatilityModel",
    "TreeVolatilityModel",
    "DeepVolatilityModel",
]


def __getattr__(name: str):
    if name in ["LinearVolatilityModel", "TreeVolatilityModel"]:
        from indiafints.models.ml_models import LinearVolatilityModel, TreeVolatilityModel

        return LinearVolatilityModel if name == "LinearVolatilityModel" else TreeVolatilityModel
    elif name == "DeepVolatilityModel":
        from indiafints.models.deep_models import DeepVolatilityModel

        return DeepVolatilityModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
