# 05 — TROUBLESHOOTING

Symptom → diagnosis → fix. Ordering follows how often each one bites. Every fix here was derived
from reading the actual code path, not guessed.

---

## 1. `make dashboard` → `ModuleNotFoundError: No module named 'streamlit'`

**Diagnosis.** `streamlit` is imported by `dashboard/app.py`, referenced by `Makefile` and the
README, but is **not** in `pyproject.toml` dependencies and is not installed (audit F1, F10).

**Fix now:**
```bash
uv pip install streamlit
```
**It will still crash**, because of three `KeyError`s in the same file. Patch these mappings in
`dashboard/app.py`:

| Line asks for | Monitor actually returns | Source |
|---|---|---|
| `cpu_summary['process_memory_mb']` | `process_ram_rss_mb` | `hardware/cpu_monitor.py` |
| `gpu_summary["cuda_available"]` | `gpu_detected` | `hardware/gpu_monitor.py` |
| `gpu_summary['allocated_vram_mb']` | `vram_used_mib` | `hardware/gpu_monitor.py` |
| `gpu_summary.get('compute_capability')` | *not provided* → use `.get(..., "n/a")` | `hardware/gpu_monitor.py` |

Also rename the figure path `var_backtest_exceedances.png` → `var_backtest_breaches.png`.
Proper remediation: [08_UPGRADING_THE_PROJECT.md](08_UPGRADING_THE_PROJECT.md) item U1.

---

## 2. `make setup` succeeds but Phase 5 / ONNX / hardware code fails to import

**Diagnosis.** `pyproject.toml` omits `torch`, `onnx`, `onnxruntime`, `psutil`, `streamlit`. The
current venv works only because `uv.lock` happens to contain them (F10).

**Fix:**
```bash
uv pip install torch onnx onnxruntime psutil streamlit
```
**Real fix:** add them to `[project].dependencies` / an `[project.optional-dependencies].ml`
extra. Until that is done, `make setup` does not reproduce a working environment, and a new
machine will fail at `make deep`.

---

## 3. `torch.cuda.is_available()` is True but kernels fail, or GPU speedup is absent

**Diagnosis.** The repo text (`docs/sources.md`, `reports/optimization/codebase_audit.md`) refers
to a `+cu126` wheel, which **cannot** run sm_120 (RTX 5060, Blackwell, CC 12.0). The installed
wheel is `2.14.1+cu130` and does work.

**Check honestly — never trust `is_available()`:**
```bash
.venv/Scripts/python.exe -c "import torch;print(torch.__version__, torch.cuda.get_device_capability(0));print(torch.zeros(1,device='cuda')+1)"
```
If the second line raises, CUDA is not executable and `is_cuda_executable()` in
`models/deep_models.py` will correctly route you to CPU.

**Fix:** install a CUDA 13 build (`uv pip install torch --index-url https://download.pytorch.org/whl/cu130`),
then restart the process. Also expect *no* speedup for the LSTM: at 2 869 × 30 × 12 inputs the
kernel-launch overhead dominates (measured 0.91×). That is a result, not a bug.

---

## 4. `sklearn` fails with `ImportError` / `_binning` under Windows SmartAppControl

**Diagnosis.** Windows Smart Application Control blocks
`sklearn.ensemble._hist_gradient_boosting._binning`. This is machine policy, not code.

**What already works:** `ml_models.py` imports sklearn lazily; `tests/conftest.py` contains a
skip fixture, which is why 2 of the 70 collected tests are skipped on this machine.

**Do not** remove those guards. To run the blocked paths, exclude the directory from
SmartAppControl or run in WSL — either is a user policy decision, not a repo change.

---

## 5. `make regimes` → `FileNotFoundError: runs/..._validation_preds.parquet`

**Diagnosis.** Phase 6 reads the prediction files Phase 3–5 write. It does not refit anything.

**Fix:** run the producers first, in order:
```bash
make baselines && make ml && make deep && make regimes
```
Same for `make uncertainty`, which additionally needs all three.

---

## 6. EGARCH QLIKE changes between runs

**Diagnosis.** `GarchBaselineModel.predict` uses `method="simulation"`, 250 paths, drawn from
NumPy's global RNG with no seed anywhere in the package (F4).

**Fix (temporary):** seed before calling:
```python
import numpy as np; np.random.seed(42)
```
**Interpretation:** every EGARCH number in `phase3_baseline_results.md` is a Monte-Carlo estimate
with unquantified simulation error. Do not report EGARCH differences smaller than that error.

---

## 7. Feature matrix has 44/52 columns instead of 65

**Diagnosis.** The cross-asset block is skipped silently when `banknifty_close` or
`indiavix_close` is missing, or when `feature_groups.cross_asset.enabled: false`. Nothing asserts
the column count.

**Check:**
```bash
.venv/Scripts/python.exe -c "import pandas as pd;print(pd.read_parquet('data/processed/train_features_raw.parquet').shape)"
```
Expect `(2869, 65)`. Re-run `make download` (both covariate tickers must be present) and
`make features`.

---

## 8. Unicode / `UnicodeEncodeError` on Windows console

**Diagnosis.** The phase scripts print `✓`, `≥`, `→`; the default Windows console codepage is
cp1252.

**Already handled** in most scripts:
```python
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
```
If a new script hits this, copy those three lines. Alternatively `set PYTHONIOENCODING=utf-8`.

---

## 9. `onnxruntime` has no `CUDAExecutionProvider`

**Diagnosis.** `onnxruntime-directml` replaces the standard wheel, so only
`['DmlExecutionProvider', 'CPUExecutionProvider']` exist. There is also no
`VitisAIExecutionProvider`, so **no NPU EP is installed** (F14).

**Do not** label a DirectML measurement as an NPU measurement. DirectML dispatches to a DirectML
device — in practice the iGPU. On this laptop DirectML was also **slower** than CPU
(1.713 ms vs 0.085 ms at batch 498) despite identical QLIKE.

**Fix if you genuinely need the NPU:** install the Vitis AI EP and its driver, then verify
`ort.get_available_providers()` contains it *before* benchmarking.

---

## 10. `predict_live.py` gives a regime that contradicts Phase 6

**Diagnosis.** Three different regime definitions exist (F6): the detector (train quantiles +
drawdown), the uncertainty script (quantiles only), and `predict_live.py` (**hardcoded**
15.90 / 21.03). If features are rebuilt on a new download, the hardcoded thresholds are stale.

**Fix:** replace the constants with a `RegimeDetector` fitted once and persisted to JSON. Until
then, treat the CLI label as indicative only.

---

## 11. Numbers in a report look stale or inconsistent with a re-run

**Diagnosis.** Several known causes, in order of likelihood:

1. EGARCH simulation noise (§6).
2. Median imputation of missing GARCH forecast rows inside `predict` (F5) — the last evaluation
   date is silently filled with the window median.
3. Padded deep-model predictions for the first 29 rows (F7) — ~6 % of the 498-row validation set
   is a repeated median, not a forecast.
4. Raw data re-downloaded, changing hashes (see
   [03_DATASET_REFERENCE.md](03_DATASET_REFERENCE.md) §2).

Each of these is a real defect with an entry in
[08_UPGRADING_THE_PROJECT.md](08_UPGRADING_THE_PROJECT.md); none is fixed in the current HEAD.

---

## 12. `ruff` fails on a file you did not touch

`make lint` checks the whole tree, including untracked files under `docs/` if they contain
Python. Run `ruff check <path>` on your own change, and only then the full `make check`.

---

## 13. `uv run` re-resolves and downgrades packages

**Diagnosis.** `uv run` reconciles against `pyproject.toml`; since torch/onnx are missing there,
it may remove or fail them.

**Workaround:** call the venv interpreter directly:
```bash
.venv/Scripts/python.exe scripts/run_deep_experiments.py
```
Or add the missing dependencies (§2), which fixes the cause.

---

## 14. Quick triage order

When something is wrong and you have one minute, run these four:

```bash
uv run pytest tests/ -q                       # is the code itself broken?
.venv/Scripts/python.exe -c "import pandas as pd;print(pd.read_parquet('data/processed/train_features_raw.parquet').shape)"   # is the data the expected shape?
git status --short                            # has anything moved under data/ or runs/?
.venv/Scripts/python.exe -c "import torch,onnxruntime as o;print(torch.__version__,o.get_available_providers())"               # is the environment the audited one?
```
