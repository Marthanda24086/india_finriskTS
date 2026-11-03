"""Pytest configuration and shared fixtures.

SmartAppControl guard
---------------------
Windows SmartAppControl (Application Control Policy) can block certain Cython
.pyd extensions in non-standard locations (e.g. on a D: drive venv) even after
Unblock-File has removed the Zone.Identifier stream.  The most commonly blocked
file is ``sklearn.ensemble._hist_gradient_boosting._binning``.

We probe for this at collection time; if the import fails we expose a module-level
``SKLEARN_ENSEMBLE_AVAILABLE`` flag that individual tests can use via the
``require_sklearn_ensemble`` fixture (which calls ``pytest.skip`` automatically).
"""

import importlib

import pytest

# ---------------------------------------------------------------------------
# Probe sklearn.ensemble availability (blocked by SmartAppControl on some runs)
# ---------------------------------------------------------------------------
_SKLEARN_ENSEMBLE_AVAILABLE: bool = True
try:
    importlib.import_module("sklearn.ensemble")
except ImportError:
    _SKLEARN_ENSEMBLE_AVAILABLE = False


@pytest.fixture
def require_sklearn_ensemble():
    """Skip the test if sklearn.ensemble is blocked by Application Control."""
    if not _SKLEARN_ENSEMBLE_AVAILABLE:
        pytest.skip(
            "sklearn.ensemble blocked by Windows SmartAppControl "
            "(Application Control Policy); skipping tree-ensemble tests."
        )


# ---------------------------------------------------------------------------
# Convenience: mark that requires the fixture inline (for parametrize compat)
# ---------------------------------------------------------------------------
sklearn_ensemble = pytest.mark.skipif(
    not _SKLEARN_ENSEMBLE_AVAILABLE,
    reason=(
        "sklearn.ensemble blocked by Windows Application Control Policy "
        "(SmartAppControl). Run from a whitelisted directory or disable the policy."
    ),
)
