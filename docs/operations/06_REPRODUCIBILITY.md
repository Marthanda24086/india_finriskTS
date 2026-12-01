# 06 — REPRODUCIBILITY

What is recorded, what is not, and exactly how to get the same numbers again. Rule **R7** requires
config, seed, commit, data hash, library versions and timings; this document says which of those
actually exist in the repository.

---

## 1. Reproducibility scorecard

| Requirement (R7) | Status | Where it lives |
|---|---|---|
| Config | 🟡 partial | `configs/split.yaml` and `features.yaml` are genuinely read; `models.yaml` is not (F12) |
| Seed | 🟡 partial | 42 for deep models and RF/LightGBM; **absent for EGARCH simulation** (F4) |
| Git commit | ❌ not recorded | `get_git_commit_hash()` exists in `indiafints`, no run script calls it |
| Data hash | ✅ | `data/raw/manifest.json`, three SHA-256 values |
| Library versions | ❌ stale | `docs/sources.md` lists torch `+cu126`, numpy `2.4.2`; reality is `+cu130`, `2.5.4` (F11) |
| Timings | ✅ partial | Phase tables embed script runtime; `reports/optimization/*.csv` carry benchmark timings |
| Environment spec | 🟡 | `uv.lock` pins everything; `pyproject.toml` under-specifies (F10) |

---

## 2. The pins that produced the reported numbers

| Component | Value |
|---|---|
| OS | Windows 11 (build 26300) |
| CPU | AMD Ryzen AI 7 350, 8C/16T |
| RAM | 16 GB |
| GPU | NVIDIA RTX 5060 Laptop, 8 GB, CC 12.0 (sm_120) |
| Python | 3.12.13 (CPython MSC v.1944 64-bit) |
| torch | 2.14.1+cu130 |
| onnxruntime | 1.24.4 (DirectML build) |
| NumPy | 2.5.4 |
| pandas | 3.1.0 |
| SciPy | 1.18.1 |
| statsmodels | 0.15.0 |
| yfinance | 1.7.0 |
| scikit-learn / lightgbm | per `uv.lock` |
| Commit | `072be10` (`opt/hardware-acceleration`) |

Verify in one line:
```bash
.venv/Scripts/python.exe -c "
import sys,torch,numpy,pandas,scipy,statsmodels,yfinance,onnxruntime as ort
print(sys.version.split()[0], torch.__version__, numpy.__version__, pandas.__version__,
      scipy.__version__, statsmodels.__version__, yfinance.__version__, ort.__version__)"
```

---

## 3. Seeds

| Component | Seed | Location |
|---|---|---|
| Deep models | 42 | `DeepVolatilityModel(seed=42)` → `torch.manual_seed` |
| Random Forest / LightGBM (experiments) | 42 | `scripts/run_ml_experiments.py` |
| RF in uncertainty script | 42 | `scripts/run_uncertainty_experiments.py:136` |
| Benchmark models | 42 | `benchmark_baseline.py:184`, `benchmark_cpu_threading.py:59`, `benchmark_nvidia_gpu.py:79` |
| GARCH / EGARCH / GJR | — | `arch` MLE is deterministic; **EGARCH forecasting is not** |
| Conformal | — | deterministic given inputs; no randomness |

`torch.manual_seed` alone does not guarantee bitwise-identical GPU training (cuDNN autotuning,
non-deterministic kernels). Expected behaviour: identical or near-identical QLIKE, not identical
weights.

---

## 4. Determinism matrix

| Artefact | Re-run identical? | Caveat |
|---|---|---|
| `data/raw/*.parquet` | ❌ | Yahoo revises history and appends sessions |
| `aligned_daily.parquet` | ✅ given the same raw files | |
| `*_features_*.parquet` | ✅ | pure pandas, no randomness |
| `*_targets.parquet` | ✅ | |
| HAR / Log-HAR | ✅ | OLS closed form |
| GARCH | ✅ | analytic aggregation |
| EGARCH | ❌ | 250 unseeded simulation paths (F4) |
| Ridge / Lasso / ElasticNet | ✅ | deterministic solvers |
| LightGBM / RF | ✅ | `random_state=42` (thread-count can still perturb float summation at the 1e-6 level) |
| LSTM / PatchTST / iTransformer | ⚠️ | seeded, but GPU kernels are not bitwise deterministic |
| Conformal coverage | ✅ | |
| VaR backtest | ✅ | |

Practical consequence: **two `make baselines` runs can disagree in the third decimal for EGARCH
only.** If you see a disagreement anywhere else, something changed.

---

## 5. Exact reproduction procedure

```bash
# 0. clean checkout at the reported commit
git switch --detach 072be10

# 1. environment (see troubleshooting §2 for the missing deps)
make setup
uv pip install torch onnx onnxruntime psutil          # not declared in pyproject (F10)

# 2. data — only if you accept that hashes will change
make download && make validate

#    OR reuse the exact audited inputs: copy data/raw/*.parquet + manifest.json,
#    then check hashes against docs/operations/03_DATASET_REFERENCE.md §2

# 3. features  (9 ms)
make features

# 4. models
make baselines && make ml && make deep
make regimes && make uncertainty
make figures

# 5. verify the artefacts were rewritten
git status --short reports/ runs/
```

**To avoid re-downloading** (recommended): the processed parquets are small enough to keep
(`data/processed` ≈ a few MB). Restoring `data/processed/*` plus `data/raw/manifest.json` is
enough to reproduce every report, because all phase scripts read `data/processed` only.

---

## 6. Recording a run properly (what to add today)

No run metadata is written automatically. Until U6 in
[08_UPGRADING_THE_PROJECT.md](08_UPGRADING_THE_PROJECT.md) lands, record it by hand, or use this
snippet in a notebook alongside any exploratory run:

```python
import subprocess, sys, hashlib, json, platform
import numpy as np, torch, pandas as pd

meta = {
    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "platform": platform.platform(),
    "seed": 42,
    "data_sha": {k: v["sha256"] for k, v in json.load(open("data/raw/manifest.json")).items()},
}
print(json.dumps(meta, indent=2))
```

The `dirty` flag matters more than the commit: most results in `reports/` were produced with
uncommitted working-tree changes.

---

## 7. Known limits on reproducibility

1. **Data revision.** Yahoo back-adjusts and re-reports; the manifest hashes are the only pin.
2. **EGARCH Monte-Carlo.** Unseeded; third-decimal instability (F4).
3. **GPU non-determinism.** Seeded but not bitwise reproducible.
4. **Silent imputation.** GARCH forecasts are median-filled for missing rows (F5), so "the same
   code" on a different date range changes which rows are fabricated.
5. **Stale version record.** `docs/sources.md` disagrees with the installed environment (F11);
   trust §2 of this document and the live probe, not `sources.md`.
6. **No CI.** Nothing enforces that the committed reports correspond to the committed code (F19).
