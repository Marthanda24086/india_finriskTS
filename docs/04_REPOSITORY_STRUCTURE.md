# 04 — REPOSITORY STRUCTURE

A navigation guide, not a file listing. For each file: why it exists, what it does, who calls
it, what it depends on, and whether you need it to run anything.

---

## 1. Tree

```
india_finriskTS/
├── AGENTS.md                     operating contract R1–R12
├── DECISIONS.md                  D1–D21 methodological decisions
├── PROGRESS.md                   phase checklist
├── README.md                     project front page
├── Makefile                      task runner (all real entry points)
├── pyproject.toml                packaging + deps + ruff + pytest config
├── uv.lock                       resolved lockfile
│
├── configs/
│   ├── data.yaml                 instruments, dates, provider, validation policy
│   ├── split.yaml                FROZEN train/val/test boundaries
│   ├── features.yaml             feature groups, windows, target horizon
│   ├── models.yaml               hyper-parameters (largely unused — see F12)
│   └── experiments.yaml          experiment definitions (unused — see F12)
│
├── data/
│   ├── README.md
│   ├── raw/                      immutable OHLCV parquet + manifest.json
│   ├── interim/aligned_daily.parquet
│   └── processed/                9 split parquets + feature_metadata.json
│
├── src/indiafints/
│   ├── __init__.py               __version__ = "0.1.0"
│   ├── data/
│   │   ├── providers.py          DataProvider, YahooProvider, CsvImportProvider, compute_sha256
│   │   ├── validation.py         DataValidator, ValidationReport, ValidationFinding
│   │   ├── alignment.py          align_and_clean
│   │   └── preprocessing.py      compute_log_returns, compute_qlike, load_yaml_config,
│   │                             get_git_commit_hash, get_environment_info
│   ├── features/
│   │   ├── returns.py            build_return_features
│   │   ├── volatility.py         build_volatility_features
│   │   ├── cross_asset.py        build_cross_asset_features
│   │   └── builder.py            FeatureBuilder, FeatureMetadata, RobustTrainScaler
│   ├── targets/
│   │   └── realised_volatility.py  compute_future_sum, compute_realised_variance,
│   │                               compute_parkinson_variance, compute_garman_klass_variance,
│   │                               compute_target_dataset
│   ├── models/
│   │   ├── base.py               VolatilityModel (ABC)
│   │   ├── har.py                HarRvModel
│   │   ├── garch.py              GarchBaselineModel, GJRGarchModel
│   │   ├── ml_models.py          LinearVolatilityModel, TreeVolatilityModel
│   │   ├── deep_models.py        LSTMVolatilityNet, PatchTSTVolatilityNet,
│   │   │                         iTransformerVolatilityNet, SequenceDataset,
│   │   │                         DeepVolatilityModel, is_cuda_executable, _amp_dtype
│   │   ├── mlp_onnx.py           CompactVolatilityMLP, OnnxVolatilityModel, export_mlp_to_onnx
│   │   ├── evaluation.py         evaluate_forecasts, compute_loss_series, diebold_mariano_test
│   │   └── __init__.py           eager exports + lazy __getattr__ for ML/deep
│   ├── regimes/
│   │   ├── detector.py           RegimeDetector
│   │   └── evaluation.py         evaluate_regimes
│   ├── uncertainty/
│   │   ├── conformal.py          SplitConformalPredictor, RollingConformalPredictor,
│   │   │                         coverage_by_regime, CoverageMode
│   │   └── risk_metrics.py       compute_var_es, kupiec_pof_test, christoffersen_cc_test,
│   │                             compute_violations
│   ├── hardware/
│   │   ├── hardware_detector.py  HardwareDetector + CPUInfo/GPUInfo/NPUInfo dataclasses
│   │   ├── resource_manager.py   ExecutionPolicy, ResourceManager
│   │   ├── benchmark.py          BenchmarkHarness, BenchmarkResult
│   │   ├── cpu_monitor.py        CPUMonitor, CPUMetrics
│   │   ├── gpu_monitor.py        GPUMonitor, GPUMetrics
│   │   └── npu_monitor.py        NPUMonitor, NPUMetrics
│   └── visualisation/
│       └── eda.py                6 plotting functions
│
├── scripts/
│   ├── download_data.py          ingest + validate + align + EDA
│   ├── validate_data.py          re-validate raw parquet
│   ├── build_features.py         features + targets + splits
│   ├── run_baselines.py          HAR / Log-HAR / GARCH / EGARCH
│   ├── run_ml_experiments.py     Ridge/Lasso/ENet/RF/LightGBM + H1 ablation + H2
│   ├── run_deep_experiments.py   LSTM / PatchTST / iTransformer + H3
│   ├── run_regime_experiments.py regime stratification + H5
│   ├── run_uncertainty_experiments.py  conformal + VaR backtest (H6, H7)
│   ├── generate_phase7_figures.py      2 publication figures
│   ├── predict_live.py          CLI risk report
│   ├── benchmark_baseline.py    9-component baseline timing
│   ├── benchmark_cpu_threading.py     1/2/4/8/16-thread scaling
│   ├── benchmark_nvidia_gpu.py        CPU vs CUDA per architecture
│   └── benchmark_amd_npu.py           ONNX CPU vs DirectML + feasibility report
│
├── dashboard/app.py              Streamlit UI (BROKEN)
├── models/checkpoints/mlp_volatility.onnx
├── runs/                         3 prediction parquets
├── reports/
│   ├── FINAL_REPORT.md
│   ├── tables/                   phase3…phase7 tables + data_quality
│   ├── figures/                  11 PNGs
│   └── optimization/             codebase_audit, hardware_report, benchmarks, feasibility
├── tests/                        11 test modules, 68 test functions
└── docs/                         this documentation system
```

---

## 2. File-by-file

### Root

| File | Why it exists | Essential to run? | Notes |
|---|---|---|---|
| `AGENTS.md` | The operating contract: no fabrication, time safety, test lock, laptop-first, gate discipline | No (but governs every decision) | R4/R5 are the two rules that shape the whole design |
| `DECISIONS.md` | 21 dated decisions with rejected alternatives | No | The best single document for *why*; read D4, D6, D8, D9, D10, D19, D20 first |
| `PROGRESS.md` | Phase checklist | No | Says all phases complete; H4 claim is wrong (F3) |
| `README.md` | Front page, hypothesis summary table, install, commands | No | Test-count badge stale (68, not 55) |
| `Makefile` | Canonical entry points | Yes | `dashboard` target fails (streamlit missing) |
| `pyproject.toml` | Build + deps + ruff + pytest config | Yes | Missing torch/onnx/onnxruntime/psutil/streamlit (F10) |
| `uv.lock` | Pinned resolution | Yes for `uv sync` | Contains the packages pyproject forgot |

### `configs/`

| File | Consumed by | Actually used keys |
|---|---|---|
| `data.yaml` | `download_data.py`, `validate_data.py` | `instruments.*.yahoo_ticker`, `date_range`, `provider.raw_dir/interim_dir`, `validation.*`, `missing_data_policy.levels_max_ffill_days` |
| `split.yaml` | `build_features.py` → `partition_splits` | `train/validation/test.start_date/end_date` |
| `features.yaml` | `build_features.py`, `benchmark_baseline.py` → `FeatureBuilder` | `feature_groups.returns.lags/cumulative_windows`, `feature_groups.volatility.rolling_windows/ewma_spans`, `target.horizon_days` |
| `models.yaml` | **nothing** | — (F12) |
| `experiments.yaml` | **nothing** | — (F12) |

Keys present but ignored: `features.yaml: target.proxy`, `transformations.winsorize`,
`transformations.scaler`, `feature_groups.*.enabled`, `feature_groups.*.available_at`,
`cross_asset.rolling_correlation_windows`, `vix_spreads`; `data.yaml: provider.primary/fallback`;
`models.yaml` entirely; `experiments.yaml` entirely.

### `src/indiafints/data/`

| Symbol | Called by | Purpose |
|---|---|---|
| `YahooProvider.fetch` | `download_data.py` | download → parquet → manifest |
| `compute_sha256` | provider, tests | provenance |
| `DataValidator.validate` | `download_data.py`, `validate_data.py`, tests | 8 quality checks |
| `align_and_clean` | `download_data.py` | calendar + ffill policy |
| `compute_log_returns` | `builder.py`, EDA, tests | $r_t=\ln(P_t/P_{t-1})$ |
| `compute_qlike` | `evaluation.py` | $ \ln h + y/h $ |
| `load_yaml_config` | every script | YAML → dict |
| `get_git_commit_hash`, `get_environment_info` | **nothing** | reproducibility helpers, unused |

### `src/indiafints/features/`

| Symbol | Emits | Window parameters |
|---|---|---|
| `build_return_features` | `ret_lag{0,1,2,3,5,10,21}`, `ret_sq_*`, `ret_abs_*`, `ret_sign_lag0`, `ret_cum_{5,10,21}d` | `lags`, `cumulative_windows` |
| `build_volatility_features` | `vol_roll_std_Wd`, `vol_roll_ann_Wd`, `vol_past_rv_Wd` (W ∈ 5,10,20,30,60), `vol_ewma_Sd` (S ∈ 10,20,60), `vol_downside_semivar_{20,60}d`, `vol_vol_of_vol_20d`, `vol_drawdown_{20,60}d`, `vol_parkinson_{5,20}d` | `rolling_windows`, `ewma_spans` |
| `build_cross_asset_features` | `cross_bank_ret_lag{0,1}`, `cross_relative_ret_bank`, `cross_bank_{corr,cov,beta}_{20,60}d`, `cross_vix_level`, `cross_vix_diff_{1,5}d`, `cross_vix_log_diff_1d`, `cross_vrp_spread_20d`, `cross_vix_rv_ratio_20d` | hardcoded [20, 60] |
| `FeatureBuilder` | 65 features + 6 targets + splits | orchestrator |
| `RobustTrainScaler` | median/IQR scaling | fit on train only |

### `src/indiafints/models/`

| Symbol | Trained how | Returns | Threads / device |
|---|---|---|---|
| `HarRvModel` | `sm.OLS` on 3 HAR components | variance | CPU |
| `GarchBaselineModel` | `arch_model(...).fit(disp="off")` in `arch`, returns ×100 | variance (sum h.1–h.5) | CPU, BLAS |
| `LinearVolatilityModel` | sklearn linear on log-RVOL | variance × smearing | CPU |
| `TreeVolatilityModel` | LightGBM or RF on log-RVOL | variance × smearing | RF `n_jobs=-1`, LGB default |
| `DeepVolatilityModel` | Adam, MSE, 25 epochs, grad clip 1.0 | variance × smearing | CUDA if executable, else 8-thread CPU |
| `OnnxVolatilityModel` | inference only | variance × smearing | ONNX EP (CPU or Dml) |
| `evaluate_forecasts` | — | 7 metrics | — |
| `diebold_mariano_test` | — | `(stat, p)` | — |

`models/__init__.py` exports the econometric models eagerly and ML/deep lazily through
`__getattr__` — deliberate, to avoid loading sklearn DLLs at import time under Windows
SmartAppControl.

### `src/indiafints/uncertainty/`, `regimes/`, `hardware/`, `visualisation/`

| Module | Public API | Consumed by |
|---|---|---|
| `conformal.py` | `SplitConformalPredictor`, `RollingConformalPredictor`, `coverage_by_regime` | `run_uncertainty_experiments.py`, `predict_live.py`, `generate_phase7_figures.py`, `test_uncertainty.py` |
| `risk_metrics.py` | `compute_var_es`, `kupiec_pof_test`, `christoffersen_cc_test`, `compute_violations` | same three + `test_uncertainty.py` |
| `detector.py` | `RegimeDetector` | `run_regime_experiments.py`, `test_regimes.py` |
| `evaluation.py` | `evaluate_regimes` | `run_regime_experiments.py`, `test_regimes.py` |
| `hardware_detector.py` | `HardwareDetector.detect_all()` | `test_hardware.py`; benchmarks read pieces |
| `resource_manager.py` | `ResourceManager`, `ExecutionPolicy` | `benchmark_cpu_threading.py`, `benchmark_nvidia_gpu.py`, dashboard |
| `benchmark.py` | `BenchmarkHarness.run_benchmark` | `benchmark_nvidia_gpu.py`, `test_hardware.py` |
| `cpu_monitor.py`, `gpu_monitor.py`, `npu_monitor.py` | `*.sample()`, `*.get_summary()` | dashboard (broken), `benchmark_amd_npu.py` |
| `eda.py` | 6 plot functions | `download_data.py` |

### `scripts/`

| Script | CLI args | Reads | Writes | Runtime |
|---|---|---|---|---|
| `download_data.py` | `--config` | Yahoo | raw, interim, data_quality.md, 6 figures | network-bound |
| `validate_data.py` | `--config` | `data/raw/*.parquet` | stdout only | < 1 s |
| `build_features.py` | `--interim --features-cfg --split-cfg --output-dir` | interim parquet | 9 processed parquets + metadata | < 1 s |
| `run_baselines.py` | `--processed --reports` | train/val parquets | phase3 table, preds, figure | ~1 s |
| `run_ml_experiments.py` | `--processed --reports` | sealed train/val | phase4 ×2 tables, preds, 2 figures | ~2 s |
| `run_deep_experiments.py` | `--processed --reports` | sealed train/val | phase5 table, preds, figure | 1–3 min GPU / 4 min CPU |
| `run_regime_experiments.py` | `--processed --runs --reports` | train/val + 3 pred parquets | phase6 table, figure | ~1 s |
| `run_uncertainty_experiments.py` | none | all splits + preds + raw NSEI | phase7 ×2 tables | ~5 s |
| `generate_phase7_figures.py` | none | same | 2 figures at 300 dpi | ~3 s |
| `predict_live.py` | `--origin` | all splits | stdout | ~2 s |
| `benchmark_baseline.py` | none | processed + interim | baseline_benchmarks.csv | ~30 s |
| `benchmark_cpu_threading.py` | none | processed | cpu_memory_benchmarks.csv | ~1 min |
| `benchmark_nvidia_gpu.py` | none | processed | nvidia_benchmarks.csv | ~8 min |
| `benchmark_amd_npu.py` | none | processed | ONNX checkpoint + amd_npu CSVs/markdown | ~2 min |

### `tests/`

| Module | Tests | Guards |
|---|---|---|
| `test_no_leakage.py` | 5 | feature causality, target lookahead, scaler isolation, trailing NaN, future corruption |
| `test_uncertainty.py` | 18 | conformal invariants, coverage, VaR/ES signs, Kupiec, Christoffersen |
| `test_hardware.py` | 10 | detector/monitor/manager/harness smoke |
| `test_baselines.py` | 7 | HAR, Log-HAR smearing, GARCH, EGARCH, GJR, metrics, DM identity |
| `test_validation.py` | 7 | each validator check |
| `test_returns.py` | 5 | log-return additivity, QLIKE properties |
| `test_ml_models.py` | 5 | ridge, lasso sparsity, elasticnet, LGBM, RF |
| `test_deep_models.py` | 4 | dataset indexing, LSTM, PatchTST, iTransformer |
| `test_providers.py` | 3 | sha256, describe, CSV import |
| `test_regimes.py` | 2 | detector thresholds, ranking inversion |
| `test_smoke.py` | 2 | package import, configs load |

---

## 3. "Where do I edit X?"

| I want to… | Edit | Then |
|---|---|---|
| add a feature | `features/<group>.py` + register in `features/builder.py` | `scripts/build_features.py`; `tests/test_no_leakage.py`; `implementation/03_FEATURE_ENGINEERING.md` |
| change the target horizon | `configs/features.yaml: target.horizon_days` (+ `evaluation.py` annualisation if ≠ 5) | rebuild features, re-run all phases |
| add a model | new module implementing `VolatilityModel`; export in `models/__init__.py` | new `run_*` script or extend an existing one; add a test |
| change the split | `configs/split.yaml` — **never after seeing test results** (R5) | rebuild features; re-run everything; update `DECISIONS.md` |
| change a quality check | `data/validation.py` | `tests/test_validation.py` |
| add a metric | `models/evaluation.py::evaluate_forecasts` + `compute_loss_series` for DM | all tables regenerate automatically |
| change regime definitions | `regimes/detector.py` **and** `predict_live.py` **and** `run_uncertainty_experiments.py` (F6) | `run_regime_experiments.py` |
| change VaR assumptions | `uncertainty/risk_metrics.py::compute_var_es` | `run_uncertainty_experiments.py`, `predict_live.py` |
| speed up deep training | `models/deep_models.py` device/AMP block | `scripts/benchmark_nvidia_gpu.py` |
| fix the dashboard | `dashboard/app.py` key names (F1) + add `streamlit` to pyproject | `make dashboard` |
| add a data source | new `DataProvider` subclass in `data/providers.py` + `configs/data.yaml` | `docs/sources.md` (R2) |

---

## 4. Dead / vestigial code you should know about

Not harmful, but do not build on them assuming they work:

| Item | Why it is dead |
|---|---|
| `CoverageMode` in `conformal.py` | defined, never used |
| `val_pred_rv["LSTM"]` and `test_pred_rv["LSTM"] = har_test_rv_pred` in `run_uncertainty_experiments.py` | the LSTM alias is never evaluated; if enabled it would silently report HAR-RV numbers as LSTM |
| `GJRGarchModel` | implemented and tested, not used in any experiment |
| `CsvImportProvider` | implemented and tested, not wired to a script |
| `get_environment_info`, `get_git_commit_hash` | never called |
| `typer` dependency | never imported |
| `configs/models.yaml`, `configs/experiments.yaml` | never loaded |
| `data/processed/feature_metadata.json` | written, read by nothing |
| `plot_*` functions beyond the 6 used | all 6 are used; `setup_style` is internal |
| `reports/optimization/codebase_audit.md` | superseded by this audit (its GPU section is now wrong — torch is cu130) |
