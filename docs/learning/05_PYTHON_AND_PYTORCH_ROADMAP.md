# 05 — PYTHON AND PYTORCH ROADMAP

The tooling skills this repository actually demands, as drills rather than reading lists. Every
drill has a completion test you can run.

---

## 1. pandas for time series (not for spreadsheets)

| Drill | Why | Completion test |
|---|---|---|
| Build a `DatetimeIndex` from NSE session dates and reindex | alignment is the heart of `data/alignment.py` | no duplicate index; missing sessions are `NaN`, not `NaT` |
| `rolling(window, min_periods=window)` vs `min_periods=1` | partial windows are audit F15 | show the first 20 rows are `NaN` with the strict version |
| `ewm(span=s, adjust=False)` by hand | EWMA vol recursions | match pandas to 1e-12 for 10 steps |
| `shift(-1)` vs `shift(1)` | the entire leakage question | perturb the last row and prove the shifted series is unchanged |
| `.loc[date]` slicing with a `DatetimeIndex` | split boundaries | reproduce the 2 869/498/1 187 row counts |
| Copy-on-Write (pandas ≥ 3) | `df["c"].replace(...)` returns a copy | demonstrate a chained assignment that silently does nothing |

Run these against the real files:
```bash
.venv/Scripts/python.exe -c "
import pandas as pd
d = pd.read_parquet('data/interim/aligned_daily.parquet')
print(d.shape, d.index.is_monotonic_increasing, d.index.has_duplicates)"
```

**Trap to memorise.** `min_periods=1` makes a "22-day average" that is really a 2-day average for
the first 21 rows, silently. It is one line in `har.py`, and it puts partial windows into training.

---

## 2. statsmodels and arch

| Drill | Completion test |
|---|---|
| Fit OLS by hand as $(X^\top X)^{-1}X^\top y$ and compare to `sm.OLS` | coefficients agree to 1e-10 |
| Fit GARCH(1,1) with `StudentsT` and read `alpha`, `beta` | $\alpha+\beta \in (0.9, 1.0)$ for NIFTY |
| Ask `arch` for `forecast(horizon=5, method="analytic")` and sum the variances | matches your closed-form recursion |
| Explain why `method="simulation"` for EGARCH needs a seed | two unseeded calls differ (audit F4) |

---

## 3. PyTorch — the five things that matter here

### 3.1 Shapes
Everything is `(batch, sequence, feature)`. In this repo: `(32, 30, 12)` for the LSTM path.
`SequenceDataset` produces windows of 30 days from ~2 869 rows → 2 840 samples.

```python
from indiafints.models.deep_models import SequenceDataset
import pandas as pd, numpy as np
X = pd.read_parquet("data/processed/train_features_scaled.parquet").values
ds = SequenceDataset(X, np.zeros(len(X)), lookback=30)
print(len(ds), ds[0][0].shape)      # expect 2839, torch.Size([30, 65])
```

### 3.2 Autograd and a gradient check
Write a 2-layer MLP in NumPy with manual backprop and verify against `torch.autograd.gradcheck`.
If your analytic gradient matches to 1e-6, you understand backprop.

### 3.3 Device and dtype
```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))
print(torch.zeros(1, device="cuda") + 1)     # the only real CUDA test
```
`is_available() == True` does **not** mean kernels execute — a `+cu126` wheel on sm_120 reports
True and then fails. That is why `is_cuda_executable()` exists.

### 3.4 AMP
`torch.autocast(device_type="cuda", dtype=torch.bfloat16)` on CC ≥ 8. BF16 needs no loss scaling
(unlike FP16). Measured: PatchTST 10.66×, iTransformer 3.37×, **LSTM 0.91×** — the LSTM is too
small to amortise launch overhead.

### 3.5 Seeds and determinism
```python
torch.manual_seed(42); torch.cuda.manual_seed_all(42)
```
This makes runs *reproducible in distribution*, not bitwise. Say so in your write-up.

---

## 4. ONNX and ONNX Runtime

| Step | Command | What to check |
|---|---|---|
| Export | `torch.onnx.export(..., opset_version=17)` | graph inputs/outputs match the torch signature |
| Parity | run both on the same batch | max abs difference < 1e-5 in FP32 |
| Providers | `ort.get_available_providers()` | `['DmlExecutionProvider','CPUExecutionProvider']` on this machine — **no NPU EP** |
| Benchmark | 100 warm-up + 1 000 timed iterations | report median, not mean |

The repo's measured outcome: DirectML was numerically identical (QLIKE −6.2746) but **20× slower**
than the CPU EP at batch 498. Write that down as the result; do not relabel it as NPU inference.

---

## 5. Repository hygiene

| Practice | In this repo |
|---|---|
| `ruff check .` + `ruff format --check .` | `make lint`, line length 100, py311 target |
| `pytest` with `--strict-markers` | markers must be registered or the run errors |
| Parquet for tabular artefacts | `data/`, `runs/` |
| Immutable raw data + manifest hashes | `data/raw/manifest.json` |
| No secrets in the tree | `.gitignore`; no credentials required by any script |
| `uv` for environments | `uv venv`, `uv pip install -e ".[dev]"` — but see F10 |

**Environment trap.** `uv run` reconciles against `pyproject.toml`, which omits torch/onnx/psutil.
If it starts removing packages, call `.venv/Scripts/python.exe` directly.

---

## 6. A 4-week drill schedule

| Week | Drill | Done when |
|---|---|---|
| 1 | pandas alignment + rolling semantics | you can explain F15 in one sentence |
| 2 | OLS by hand; GARCH fit; 5-day aggregation | your numbers match the repo's to 1e-8 |
| 3 | NumPy MLP + `gradcheck`; inspect `SequenceDataset` shapes | gradient check passes |
| 4 | ONNX export + provider benchmark | you produce a parity table and a median-latency table |

## 7. Debugging checklist for "my model gives a different number"

1. Same split rows? (`shape`, `index.min()`, `index.max()`)
2. Same features? 65 columns, same order? (`list(X.columns)[:5]`)
3. Scalers fit on train only?
4. Same target column? (`target_rv_5d` vs `target_log_rvol_5d` is the classic mistake)
5. Same seed?
6. Same loss in fitting? (MSE on log scale ≠ QLIKE)
7. Same evaluation index? (padding and median-fill both change it — F5, F7)

Nine times in ten it is item 1, 4 or 7.

## Next

[06_RESEARCH_PAPER_READING.md](06_RESEARCH_PAPER_READING.md) — how to read the literature without
being misled by it.
