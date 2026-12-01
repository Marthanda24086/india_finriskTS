# 01 — COMMAND REFERENCE

Every command that exists in this repository, what it actually does, and what it writes.
Verified against `Makefile` (15 targets) and the `argparse` blocks of all 14 scripts on
2026-11-04, HEAD `072be10`.

Conventions: `uv run` resolves the project venv from `pyproject.toml`. If `uv run` re-resolves
dependencies unexpectedly, call the interpreter directly:
`.venv/Scripts/python.exe scripts/<name>.py` (Windows) — the venv is already complete.

---

## 1. Make targets (the supported surface)

| Target | Actual command | Writes | Status |
|---|---|---|---|
| `make setup` | `uv venv --python 3.12 .venv` then `uv pip install -e ".[dev]"` | `.venv/` | ⚠️ F10 — `pyproject.toml` omits torch/onnx/psutil/streamlit, so this does **not** reproduce the working environment |
| `make check` | `make lint` then `make test` | — | ✅ |
| `make lint` | `ruff check .` + `ruff format --check .` | — | ✅ |
| `make format` | `ruff format .` + `ruff check --fix .` | source files | ✅ |
| `make test` | `pytest tests/ -v` | `.pytest_cache/` | ✅ 68 tests |
| `make download` | `python scripts/download_data.py --config configs/data.yaml` | `data/raw/*.parquet`, `manifest.json`, `data/interim/aligned_daily.parquet`, EDA figures | ✅ requires network |
| `make validate` | `python scripts/validate_data.py --config configs/data.yaml` | `reports/tables/data_quality.md` | ✅ |
| `make features` | `python scripts/build_features.py --config configs/features.yaml` | `data/processed/*.parquet`, `feature_metadata.json` | ✅ ~9 ms |
| `make baselines` | `python scripts/run_baselines.py` | `reports/tables/phase3_baseline_results.md`, `reports/figures/baselines_validation_forecasts.png`, `runs/baselines_validation_preds.parquet` | ✅ non-deterministic (F4) |
| `make ml` | `python scripts/run_ml_experiments.py` | `phase4_ml_results.md`, `phase4_h1_ablation.md`, `ml_vs_econometrics.png`, `feature_importance.png`, `runs/ml_validation_preds.parquet` | ✅ |
| `make deep` | `python scripts/run_deep_experiments.py` | `phase5_deep_results.md`, `deep_vs_lightgbm.png`, `runs/deep_validation_preds.parquet` | ✅ ~4 min CPU / ~45 s GPU |
| `make regimes` | `python scripts/run_regime_experiments.py` | `phase6_regime_results.md`, `regime_conditional_rankings.png` | ✅ needs the three `runs/*.parquet` |
| `make uncertainty` | `python scripts/run_uncertainty_experiments.py` | `phase7_conformal_coverage.md`, `phase7_risk_backtest.md`, `conformal_prediction_intervals.png` | ✅ ~1 s |
| `make figures` | `python scripts/generate_phase7_figures.py` | `conformal_prediction_intervals.png`, `var_backtest_breaches.png` | ✅ |
| `make predict` | `python scripts/predict_live.py` | stdout only | ✅ ~0.1 s |
| `make benchmark-hardware` | `benchmark_nvidia_gpu.py` then `benchmark_amd_npu.py` | `reports/optimization/nvidia_benchmarks.csv`, `amd_npu_benchmarks.csv`, `models/checkpoints/mlp_volatility.onnx` | ⚠️ ~10 min; NPU claim unverified (F14) |
| `make dashboard` | `streamlit run dashboard/app.py` | — | ❌ **fails** — streamlit not installed, and three `KeyError`s (F1) |
| `make clean` | `rm -rf .pytest_cache .ruff_cache build dist *.egg-info` | — | ✅ does **not** touch `data/` or `reports/` |

`make baselines && make ml && make deep` is the minimum to reproduce every number in
`reports/tables/phase3..phase5`. Regimes and uncertainty read the `runs/` parquets those produce.

---

## 2. Script arguments (exact, from `argparse`)

### `scripts/download_data.py`
```bash
uv run python scripts/download_data.py --config configs/data.yaml
```
| Flag | Default | Effect |
|---|---|---|
| `--config` | `configs/data.yaml` | instruments, date range, provider, validation thresholds |

Also runs validation + alignment + EDA in the same process. No `--dry-run`, no incremental
update: a re-run re-downloads the full 2008–2026 history.

### `scripts/validate_data.py`
```bash
uv run python scripts/validate_data.py --config configs/data.yaml
```
Re-validates `data/raw/*.parquet` in place and rewrites `reports/tables/data_quality.md`.
Non-zero exit is **not** guaranteed on a FAILED check — read the report.

### `scripts/build_features.py`
```bash
uv run python scripts/build_features.py \
  --interim data/interim/aligned_daily.parquet \
  --features-cfg configs/features.yaml \
  --split-cfg configs/split.yaml \
  --output-dir data/processed
```
Note: `--config` is **not** a flag here; the feature config flag is `--features-cfg`.

### `scripts/run_baselines.py` / `run_ml_experiments.py` / `run_deep_experiments.py`
```bash
uv run python scripts/run_baselines.py   --processed data/processed --reports reports
uv run python scripts/run_ml_experiments.py --processed data/processed --reports reports
uv run python scripts/run_deep_experiments.py --processed data/processed --reports reports
```

### `scripts/run_regime_experiments.py`
```bash
uv run python scripts/run_regime_experiments.py \
  --processed data/processed --runs runs --reports reports
```

### `scripts/run_uncertainty_experiments.py`
```bash
uv run python scripts/run_uncertainty_experiments.py
```
**No arguments.** Paths are hardcoded relative to the repo root.

### `scripts/predict_live.py`
```bash
uv run python scripts/predict_live.py --origin latest
uv run python scripts/predict_live.py --origin 2026-10-23
```
| Flag | Default | Effect |
|---|---|---|
| `--origin` | `latest` | `YYYY-MM-DD` or `latest` — the 15:30 IST forecast origin |

Prints point RV, three rolling-conformal bands (90/95/99 %), 1-day Gaussian VaR/ES and a regime
label. Regime thresholds inside this script are hardcoded (F6).

### Benchmark scripts (no arguments)
```bash
uv run python scripts/benchmark_baseline.py        # core workloads, CPU
uv run python scripts/benchmark_cpu_threading.py   # 1/2/4/8/16 threads
uv run python scripts/benchmark_nvidia_gpu.py      # CPU vs CUDA+BF16
uv run python scripts/benchmark_amd_npu.py         # ONNX CPU vs DirectML
```
All write into `reports/optimization/`. `benchmark_amd_npu.py` also writes the ONNX checkpoint.

---

## 3. Diagnostic one-liners

```bash
# what is in the venv
.venv/Scripts/python.exe -m pip list | grep -Ei "torch|onnx|streamlit|arch|lightgbm"

# is CUDA genuinely executable (not just "available")
.venv/Scripts/python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0));print(torch.zeros(1,device='cuda')+1)"

# which ONNX providers exist
.venv/Scripts/python.exe -c "import onnxruntime as ort;print(ort.get_available_providers())"

# dataset shapes and split boundaries
.venv/Scripts/python.exe -c "import pandas as pd;f=pd.read_parquet('data/processed/train_features_raw.parquet');print(f.shape,f.index.min(),f.index.max())"

# confirm the raw hashes still match the manifest
.venv/Scripts/python.exe -c "
import hashlib,json,pathlib
m=json.load(open('data/raw/manifest.json'))
for k,v in m.items():
    h=hashlib.sha256(pathlib.Path('data/raw',k).read_bytes()).hexdigest()
    print(k, 'OK' if h==v['sha256'] else 'CHANGED')"

# leakage gate only
uv run pytest tests/test_no_leakage.py -v
```

---

## 4. Order that actually works from a clean clone

```bash
make setup                 # ⚠️ incomplete (F10) — then install the missing four manually
make download              # 2008-01-01 .. 2026-11-01 from Yahoo
make validate
make features
make baselines && make ml && make deep
make regimes && make uncertainty
make figures
make predict --origin latest
make test
```

`make dashboard` is the only target that cannot run; see
[05_TROUBLESHOOTING.md](05_TROUBLESHOOTING.md) §1.
