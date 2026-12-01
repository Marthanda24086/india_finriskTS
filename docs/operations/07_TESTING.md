# 07 — TESTING

The suite has **68 test functions in 11 files** (plus `conftest.py` and `__init__.py`). Last
recorded run: `68 passed, 2 warnings in 18.50s`. This document says what each file proves, what
the suite cannot catch, and how to add a test that would have caught one of the audit findings.

```bash
uv run pytest tests/ -v                 # full suite, ~19 s
uv run pytest tests/test_no_leakage.py -v   # the gate that matters most
uv run pytest tests/ -q -k conformal    # subset by name
```

---

## 1. Inventory

| File | Tests | What it establishes | Business value |
|---|---|---|---|
| `test_no_leakage.py` | 5 | future-perturbation invariance, target lookahead isolation, train-only scaling, trailing-NaN horizon, shuffled-future invariance | **highest** — R4/R5 in executable form |
| `test_uncertainty.py` | 18 | split/rolling conformal shapes, 90 % coverage, monotone width in α, `q_t` variation, VaR/ES ordering and signs, Kupiec on perfect/over/zero violations, Christoffersen on iid vs clustered, violation counting | high — these are statistical invariants with known answers |
| `test_baselines.py` | 7 | HAR variance and log modes, Duan smearing, GARCH/EGARCH/GJR fit, `evaluate_forecasts` schema, DM on identical series → 0 | high |
| `test_validation.py` | 7 | clean data passes; each of duplicate dates, non-monotonic index, non-positive price, OHLC inconsistency, stale runs, extreme returns is detected | high |
| `test_ml_models.py` | 5 | Ridge/Lasso/ElasticNet/RF/LightGBM fit-and-predict contracts; Lasso sparsity | medium |
| `test_hardware.py` | 10 | detector and monitor classes return the documented keys; benchmark harness runs | **low** — asserts `isinstance(..., bool)` on one machine |
| `test_returns.py` | 5 | log-return additivity, constant price → 0, non-positive price guarded, QLIKE minimum at truth, QLIKE asymmetry | high (QLIKE is the primary metric) |
| `test_deep_models.py` | 4 | `SequenceDataset` windows, and forward-pass shapes for LSTM/PatchTST/iTransformer | medium — shape only, no learning check |
| `test_providers.py` | 3 | SHA-256 helper, Yahoo `describe()` contract, CSV import path | low |
| `test_regimes.py` | 2 | detector labels the three regimes; `evaluate_regimes` returns the expected keys | **lowest** — 2 tests for a whole phase |
| `test_smoke.py` | 2 | package imports; all five YAML files parse | low |

### `conftest.py`

Contains a skip fixture that tolerates the Windows SmartAppControl block on
`sklearn.ensemble._hist_gradient_boosting._binning`. Two tests are skipped on this machine as a
result. This is machine policy, not a code defect — do not remove the guard.

### Markers

`pyproject.toml` sets `addopts = "-v --strict-markers"` and registers **no** markers. Adding
`@pytest.mark.slow` or `@pytest.mark.gpu` without registering it first will error the whole run.
Register markers in `[tool.pytest.ini_options] markers` before using them.

---

## 2. What the suite does **not** catch

Every item below is an audit finding that a test could have caught, and it is not caught today.

| Blind spot | Finding | The test that would catch it |
|---|---|---|
| `dashboard/app.py` never imported | F1 | `test_dashboard_keys` — assert every key read by the dashboard exists in `get_summary()` |
| Split-boundary labels cross into the next split | F2 | `test_labels_stay_inside_split` — last 5 train targets must be NaN or dropped |
| EGARCH re-run differs | F4 | `test_egarch_deterministic` — two `predict` calls with a fixed seed must be equal |
| Median imputation of missing forecasts | F5 | `test_no_silent_imputation` — missing rows must be NaN, not filled |
| Three regime definitions | F6 | `test_regime_thresholds_single_source` |
| Padded deep predictions | F7 | `test_prediction_length_matches_index` — length == len(X), leading NaN |
| `pyproject` omits runtime deps | F10 | import-time smoke test in a clean venv (CI) |
| Hardcoded hardware identity | F13 | `test_npu_fields_are_probed_or_absent` |
| ONNX ≠ PyTorch numerically | — | `test_onnx_matches_torch` on a fixed batch |
| No CI at all | F19 | a workflow running `make check` on push |

`scripts/predict_live.py` and all six `run_*.py` pipelines are also untested end-to-end. Only
their libraries are tested.

---

## 3. Adding a test: the discipline

1. **Write the failing test first**, against the behaviour you want.
2. **Make it fail for the right reason.** Run it before the fix and paste the failure into the bug
   report ([../templates/BUG_REPORT_TEMPLATE.md](../templates/BUG_REPORT_TEMPLATE.md)).
3. **Assert a property, not a snapshot.** `assert coverage == 0.901` breaks on a data refresh;
   `assert 0.88 <= coverage <= 0.92` states the statistical claim.
4. **No synthetic data outside unit tests** (R1). Synthetic series are allowed *only* here.
5. Keep it under a second. The whole suite is 19 s; if a test needs a model fit, use a 200-row
   random walk, not the parquet.

Template:

```python
import numpy as np
import pandas as pd


def test_labels_stay_inside_split():
    """F2: a split's target must never be built from the next split's returns."""
    from indiafints.features.builder import FeatureBuilder

    idx = pd.bdate_range("2019-12-20", "2020-01-10")
    close = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, len(idx)))), index=idx)
    ...
    train_targets = targets.loc[targets.index <= pd.Timestamp("2019-12-31")]
    assert train_targets["target_rv_5d"].iloc[-5:].isna().all()
```

---

## 4. The five leakage tests are the contract

If you remember one thing about testing this repository, it is
`tests/test_no_leakage.py`. Each test is adversarial by design:

| Test | Attack | Passes only if |
|---|---|---|
| `test_leakage_1_future_perturbation_invariance` | overwrite prices after $t$ with garbage | feature at $t$ is unchanged |
| `test_leakage_2_target_lookahead_isolation` | perturb $r_t$ | $RV_{t,t+5}$ unchanged; it must equal $\sum_{i=1}^{5} r^2_{t+i}$ |
| `test_leakage_3_train_only_scaler_isolation` | inject extreme values into validation | train scaler parameters unchanged |
| `test_leakage_4_target_horizon_last_rows_nan` | check the tail | exactly the last `h` rows are NaN |
| `test_leakage_5_shuffled_future_invariance` | permute the future | features unchanged |

When you add a feature, add a sixth in the same spirit: perturb the data that *should not* matter
and assert nothing moves. A feature you cannot attack this way is usually not causal.

---

## 5. Before you claim a change is verified

```bash
uv run ruff check .                 # style and dead imports
uv run pytest tests/ -q             # 68 functions
uv run pytest tests/test_no_leakage.py -v   # if you touched features/targets/splits
```

Then regenerate any report your change affects — a green suite with a stale `reports/tables/` file
means the numbers you are about to quote are from the old code.
