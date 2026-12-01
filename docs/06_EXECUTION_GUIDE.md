# 06 — EXECUTION GUIDE

Every step below is real. Each entry says what it does, what it writes, how long it takes and
whether it was verified during documentation. `make` targets come from the `Makefile`; the
underlying `uv run python scripts/...` command is shown because it is more portable.

Working directory: **repository root** for every command.

---

## 0. Preconditions

```bash
# [verified] environment and data present?
uv run python -c "import indiafints, torch, pandas as pd; print(indiafints.__version__, torch.__version__, pd.read_parquet('data/processed/train_features_raw.parquet').shape)"
```

If `data/processed/` is empty you must run steps 2–4 first. If `data/interim/` is empty you
must run step 1, which needs internet access.

---

## 1. Activate / use the environment

The repo uses `uv`, so activation is optional:

```bash
# [verified] via uv (preferred — matches the Makefile)
uv run python --version          # 3.12.13

# [verified] or use the venv interpreter directly (Windows)
.venv/Scripts/python.exe --version
.venv/Scripts/pytest.exe tests/ -q

# [verified] or activate it in Git Bash
source .venv/Scripts/activate
python --version
```

`uv run` re-syncs the project environment first, which is why it is the documented path.

---

## 2. Validate dependencies

```bash
# [verified]
uv run pytest tests/ -q                 # expect: 68 passed
uv run ruff check .                     # expect: no findings (config in pyproject)
```

Do not proceed if tests fail: several phases assume the invariants those tests assert.

---

## 3. Download / refresh data

```bash
# [verified] full pipeline: download + validate + align + 6 EDA figures
make download
# equivalent:
uv run python scripts/download_data.py --config configs/data.yaml
```

Writes: `data/raw/*.parquet`, `data/raw/manifest.json`, `reports/tables/data_quality.md`,
`reports/figures/{nifty50_price_and_returns,nifty50_rolling_21d_vol,vix_vs_realised_vol,nifty50_return_distribution,cross_asset_correlation,nifty50_acf_stylised_facts}.png`,
`data/interim/aligned_daily.parquet`.

Runtime: network-bound, ~10–40 s. **Overwrites** raw files with fresh downloads — the manifest
is appended, so a changed hash is visible but nothing prevents the overwrite. If you want
byte-identical reproducibility, copy `data/raw/` aside before running this.

Offline alternative: the committed raw + interim + processed parquets are sufficient for steps
4–12. Skip this step if you only want to re-run models.

---

## 4. Re-validate data

```bash
# [verified] prints PASSED/FAILED per raw file with findings
make validate
uv run python scripts/validate_data.py --config configs/data.yaml
```

Writes: stdout only (the markdown report is produced by step 3, not by this script).

---

## 5. Generate features, targets and splits

```bash
# [verified]
make features
uv run python scripts/build_features.py \
    --interim data/interim/aligned_daily.parquet \
    --features-cfg configs/features.yaml \
    --split-cfg configs/split.yaml \
    --output-dir data/processed
```

Writes 9 parquets (`{train,validation,test}_features_{raw,scaled}.parquet`,
`{train,validation,test}_targets.parquet`) plus `feature_metadata.json`, and prints a summary
table (2869 / 498 / 1187 rows × 65 features × 6 targets).

Runtime < 1 s. Deterministic.

---

## 6. Prove there is no leakage

```bash
# [verified] the five non-negotiable tests
uv run pytest tests/test_no_leakage.py -v
```

Run this after **any** change to `features/`, `targets/` or `builder.py`. Note the suite does
**not** test split-boundary containment (audit F2) — add that test yourself; the recipe is in
[operations/07_TESTING.md](operations/07_TESTING.md) §6.

---

## 7. Train the econometric baselines

```bash
# [verified]
make baselines
uv run python scripts/run_baselines.py --processed data/processed --reports reports
```

Fits HAR-RV (variance), Log-HAR (Duan smearing), GARCH(1,1)-t, EGARCH(1,1)-t on 2008–2019;
predicts 2020–2021; writes:

- `reports/tables/phase3_baseline_results.md`
- `reports/figures/baselines_validation_forecasts.png`
- `runs/baselines_validation_preds.parquet` (4 models + `true_rv_5d`)

Runtime ~1 s. **EGARCH numbers vary run to run** (unseeded 250-path simulation, audit F4).

---

## 8. Train the machine-learning models (H1, H2)

```bash
# [verified]
make ml
uv run python scripts/run_ml_experiments.py
```

Trains Ridge(1.0), Lasso(0.01), ElasticNet(0.01, 0.5), RandomForest(200, depth 4),
LightGBM(200, depth 4, 15 leaves, lr 0.03) on the 65 scaled features; runs the H1 three-subset
ablation; DM-tests everything against HAR-RV.

Writes:

- `reports/tables/phase4_h1_ablation.md`
- `reports/tables/phase4_ml_results.md`
- `reports/figures/{feature_importance,ml_vs_econometrics}.png`
- `runs/ml_validation_preds.parquet`

Runtime ~2 s. No hyper-parameter search is performed despite `configs/models.yaml`.

---

## 9. Train the deep sequence models (H3)

```bash
# [verified] auto-selects CUDA if executable, else 8-thread CPU
make deep
uv run python scripts/run_deep_experiments.py
```

Uses a **12-feature subset** of the scaled matrix (hardcoded list in the script), 30-day
lookback, 25 epochs, batch 32, Adam(1e-3, wd 1e-4), MSE loss.

Writes:

- `reports/tables/phase5_deep_results.md`
- `reports/figures/deep_vs_lightgbm.png`
- `runs/deep_validation_preds.parquet`

Runtime: ~1–2 min on the RTX 5060; ~4 min on CPU. Measurements per architecture are in
[hardware/03_RTX_5060_CUDA.md](hardware/03_RTX_5060_CUDA.md).

Determinism: `torch.manual_seed(seed)` is set in `_build_network`, and the DataLoader shuffles
with the global generator, so a run is reproducible *if* nothing else consumes the global RNG
first. Treat deep results as seed-sensitive at the third decimal of QLIKE.

---

## 10. Evaluate foundation models

```bash
# NOT AVAILABLE — no implementation exists (audit F3/F20)
```

Design and cost estimate if you want to build it:
[implementation/09_FOUNDATION_MODELS.md](implementation/09_FOUNDATION_MODELS.md).

---

## 11. Run regime analysis (H5)

```bash
# [verified] requires runs/*_validation_preds.parquet from steps 7-9
make regimes
uv run python scripts/run_regime_experiments.py
```

Fits `RegimeDetector` on training VIX quantiles (33.3/66.7), classifies the validation period,
ranks all 12 models per regime, computes the calm-vs-turbulent Spearman correlation.

Writes `reports/tables/phase6_regime_results.md`,
`reports/figures/regime_conditional_rankings.png`.

Runtime ~1 s. Fails with `FileNotFoundError` if `runs/` is empty.

---

## 12. Run calibration experiments (H6, H7)

```bash
# [verified]
make uncertainty
uv run python scripts/run_uncertainty_experiments.py
```

Loads validation predictions as the conformal calibration set, re-fits HAR-RV (and RF when
sklearn is available) on train, predicts the **frozen** test period, computes split and rolling
conformal coverage at 90/95/99 %, converts to 1-day VaR/ES and runs Kupiec + Christoffersen.

Writes `reports/tables/phase7_conformal_coverage.md`,
`reports/tables/phase7_risk_backtest.md`. Runtime ~5 s.

---

## 13. Generate the risk figures

```bash
# [verified]
make figures
uv run python scripts/generate_phase7_figures.py
```

Writes `reports/figures/conformal_prediction_intervals.png` and
`reports/figures/var_backtest_breaches.png` at 300 dpi. Note the second file name: the dashboard
looks for `var_backtest_exceedances.png`, which does not exist (audit F1).

Runtime ~3 s.

---

## 14. Produce a live risk report

```bash
# [verified] latest session
make predict
uv run python scripts/predict_live.py

# [verified] a specific origin that exists in the test index
uv run python scripts/predict_live.py --origin 2025-03-28
```

Writes stdout only: origin date, VIX, regime label, 5-day RV and annualised vol, three conformal
bands, 1-day 95/99 % VaR and ES. Runtime ~2 s (it refits HAR-RV each call).

Caveats: regime thresholds are hardcoded (F6); the model is HAR-RV only, not the best reported
model.

---

## 15. Start the dashboard

```bash
# [verified FAILS] streamlit is not installed
make dashboard
# -> ModuleNotFoundError: No module named 'streamlit'
```

Even after `uv pip install streamlit`, `dashboard/app.py` raises `KeyError: 'process_memory_mb'`
on first render (audit F1). Fix is three lines — see
[implementation/14_DASHBOARD.md](implementation/14_DASHBOARD.md) §5.

---

## 16. Generate the final report

```bash
# There is NO script that regenerates reports/FINAL_REPORT.md.
# It is hand-assembled prose quoting numbers from reports/tables/*.md.
```

Practical path: run steps 7–13, then diff each `reports/tables/*.md` against the numbers quoted
in `reports/FINAL_REPORT.md`. They should match except EGARCH (F4) and any deep-model seed
variation. This violates R6 ("no hand-typed numbers") in letter but not in spirit as long as you
re-check.

---

## 17. Hardware benchmarks (optional)

```bash
# [verified]
uv run python scripts/benchmark_baseline.py        # ~30 s -> baseline_benchmarks.csv
uv run python scripts/benchmark_cpu_threading.py   # ~1 min -> cpu_memory_benchmarks.csv
uv run python scripts/benchmark_nvidia_gpu.py      # ~8 min -> nvidia_benchmarks.csv
uv run python scripts/benchmark_amd_npu.py         # ~2 min -> ONNX model + DirectML CSVs
```

`benchmark_nvidia_gpu.py` retrains 3 architectures twice (CPU and GPU), so it dominates the wall
clock. `benchmark_amd_npu.py` exports `models/checkpoints/mlp_volatility.onnx` and rewrites
`reports/optimization/amd_npu_feasibility.md`.

---

## 18. Makefile quick reference

| Target | Command |
|---|---|
| `setup` | `uv venv --python 3.12 .venv && uv pip install -e ".[dev]"` |
| `check` | `lint test` |
| `lint` | `ruff check . && ruff format --check .` |
| `format` | `ruff format . && ruff check --fix .` |
| `test` | `pytest tests/ -v` |
| `download` / `validate` / `features` | steps 3 / 4 / 5 |
| `baselines` / `ml` / `deep` / `regimes` / `uncertainty` / `figures` | steps 7–13 |
| `predict` | step 14 |
| `benchmark-hardware` | `benchmark_nvidia_gpu.py` then `benchmark_amd_npu.py` |
| `dashboard` | ❌ fails |
| `clean` | removes caches and build artefacts |

---

## 19. What this project does *not* have a command for

Planning must not assume these exist:

| Missing workflow | Closest existing thing |
|---|---|
| Walk-forward retraining | none — one static fit |
| Hyper-parameter search | none — literals in scripts |
| Foundation-model inference | none |
| HMM / change-point fitting | `RegimeDetector` (rule-based only) |
| ES backtest | ES is computed, never tested |
| INT8 quantisation | FP32 ONNX only |
| Experiment registry / run IDs | markdown tables and parquets |
| CI | none |
