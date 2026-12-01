# 00 — PROJECT AUDIT

**Audit date:** 4 November 2026
**Repository:** IndiaFinTS-Risk (`d:\india_finriskTS`)
**Branch audited:** `opt/hardware-acceleration`, HEAD `072be10`
**Method:** every tracked file read; 68 test functions counted; environment probed live
(`python 3.12.13`, `torch 2.14.1+cu130`, `onnxruntime 1.24.4`,
`DmlExecutionProvider` present, `streamlit` **absent**); reports and CSVs re-read for the
numbers quoted below.

This audit is evidence-based. Every claim names a file and, where useful, a symbol.
Nothing here is inferred from the project plan or from `PROGRESS.md`'s "all phases
complete" statement.

---

## 1. Functionality inventory

Status is about **code that exists and runs**, not about results that were reported.

| Component | Status | Source files | What actually happens | Limitations / findings |
|---|---|---|---|---|
| **Data ingestion** | ✅ Implemented & verified | `src/indiafints/data/providers.py` (`YahooProvider`, `CsvImportProvider`, `compute_sha256`), `scripts/download_data.py` | `yf.download` → column standardisation → parquet in `data/raw/` → SHA-256 into `manifest.json`. Fallback CSV provider loads a manually downloaded NSE file. | Yahoo is an unofficial adapter (`describe()` says `is_official: False`). CSV provider is never called by any pipeline. `download_data.py` also runs validation, alignment and EDA in one go — no `--dry-run`, no incremental update path. |
| **Data validation** | ✅ Implemented & verified | `src/indiafints/data/validation.py` (`DataValidator`, `ValidationReport`), `scripts/validate_data.py` | 8 implemented checks: duplicate dates, monotonic index, non-positive prices, OHLC consistency, stale-price runs, zero/missing volume, calendar gaps, extreme returns. Writes `reports/tables/data_quality.md`. | The class docstring/report calls it "9-point"; there are 8 checks. It is **assertion-based, not repair-based** — a FAILED report does not stop `download_data.py`. |
| **Calendar alignment** | ✅ Implemented & verified | `src/indiafints/data/alignment.py` (`align_and_clean`) | Target calendar is authoritative; level columns forward-filled ≤ 3 days with `*_is_stale` flags; returns/volume never filled. | Covariate `volume` is reindexed and left as `NaN`, never used downstream. No explicit NSE holiday calendar — the target index *is* the calendar. |
| **Feature engineering** | ✅ Implemented & verified | `features/returns.py`, `volatility.py`, `cross_asset.py`, `builder.py` (`FeatureBuilder`, `FeatureMetadata`, `RobustTrainScaler`) | 65 features: return lags/squares/abs/signs/cumulative, rolling vol & RV, EWMA, downside semivariance, vol-of-vol, drawdowns, Parkinson, Bank NIFTY returns/corr/cov/beta, VIX level/diffs/VRP/ratio. Metadata JSON records `available_at`. | See F15: HAR-style component scaling and partial-window rolling. Cross-asset block is silently skipped if `banknifty_close`/`indiavix_close` are missing, changing the column count without warning. |
| **Target construction** | ✅ Implemented & verified | `targets/realised_volatility.py` (`compute_future_sum`, `compute_realised_variance`, `compute_parkinson_variance`, `compute_garman_klass_variance`, `compute_target_dataset`) | 6 targets from `RV_{t,t+5}=Σ_{i=1..5} r²_{t+i}`: RV, RVOL, log-RVOL, annualised RVOL, Parkinson, Garman–Klass. Last 5 rows NaN by construction (tested). | Targets are computed on the **full** aligned series before splitting → boundary labels cross into the next split (F2). |
| **Data splitting** | 🟡 Partial | `FeatureBuilder.partition_splits`, `configs/split.yaml` | Frozen chronological train/val/test, `dropna` on the joined feature+target frame, scaler fit on train only. | No purge/embargo at boundaries (F2). No walk-forward. No expanding window. Single fixed split for all phases. |
| **Volatility / econometric modelling** | ✅ Implemented & verified | `models/har.py` (`HarRvModel`), `models/garch.py` (`GarchBaselineModel`, `GJRGarchModel`) | HAR-RV in variance and log mode with Duan smearing; GARCH(1,1), EGARCH(1,1) and GJR-GARCH(1,1,1) via `arch`, `StudentsT`/`skewt`, 5-day aggregation (analytic for GARCH, 250-path simulation for EGARCH), fixed-parameter filtering out of sample. | EGARCH simulation is unseeded → non-reproducible (F4). Missing forecast rows silently median-filled (F5). GJR is implemented and tested but **not used by any experiment script**. |
| **Machine learning** | ✅ Implemented & verified | `models/ml_models.py` (`LinearVolatilityModel`, `TreeVolatilityModel`), `scripts/run_ml_experiments.py` | Ridge, Lasso, ElasticNet, RandomForest, LightGBM on log-RVOL with Duan smearing; H1 feature-subset ablation; H2 benchmark vs HAR. | No hyper-parameter search despite `configs/models.yaml` grids (F12). RF hardcodes `n_jobs=-1` (thread contention, F13-adjacent). sklean/lightgbm imported lazily due to SmartAppControl. |
| **Deep learning** | ✅ Implemented & verified | `models/deep_models.py` (`LSTMVolatilityNet`, `PatchTSTVolatilityNet`, `iTransformerVolatilityNet`, `SequenceDataset`, `DeepVolatilityModel`, `is_cuda_executable`, `_amp_dtype`) | 30-day lookback sequences, 25 epochs, Adam, MSE loss, BF16 autocast on CC ≥ 8, gradient clipping, CUDA-executability probe, CPU fallback. | PatchTST head is channel-mixing, not channel-independent (F16). Padded proxy predictions (F7). Trains on MSE, not QLIKE. LSTM CUDA run was **slower** than CPU (0.91×) at this size. |
| **Foundation models** | 📋 Planned | — | **Nothing exists.** No `foundation.py`, no Chronos/TimesFM/Moirai wrapper, no dependency, no result. | Pre-registered H4 was about foundation models; the final report silently redefines H4 (F3). |
| **Regime detection** | 🟡 Partial | `regimes/detector.py` (`RegimeDetector`), `regimes/evaluation.py` (`evaluate_regimes`), `scripts/run_regime_experiments.py` | Rule-based ex-ante classifier on train-quantile India VIX thresholds + trailing 20-day drawdown; per-regime QLIKE ranking; Spearman rank correlation calm vs turbulent. | **No HMM, no CUSUM, no BOCPD, no change-point detection** anywhere in `src/`. Three inconsistent threshold definitions across phases (F6). Only 2 unit tests. |
| **Uncertainty estimation** | 🟡 Partial | `uncertainty/conformal.py` (`SplitConformalPredictor`, `RollingConformalPredictor`, `coverage_by_regime`), `scripts/run_uncertainty_experiments.py` | Split and rolling (W=252) conformal intervals on the log-RVOL scale, back-transformed to variance; finite-sample quantile correction; per-regime coverage. | Verdict tolerance is ±5 pp and one nominal level already sits at 86.2% split coverage (F18). No ACI (no α-updating), no Mondrian conformal, no quantile regression though the docs mention it. |
| **Financial risk** | 🟡 Partial | `uncertainty/risk_metrics.py` (`compute_var_es`, `kupiec_pof_test`, `christoffersen_cc_test`, `compute_violations`), `scripts/predict_live.py` | Gaussian zero-mean 1-day VaR/ES from RV/5; Kupiec POF and Christoffersen CC likelihood-ratio tests. | ES is computed but **never backtested** (no Acerbi–Szekely), although H7's falsification condition names ES (F17). No portfolio, no volatility targeting, no risk budgeting. |
| **Evaluation** | ✅ Implemented & verified | `models/evaluation.py` (`evaluate_forecasts`, `compute_loss_series`, `diebold_mariano_test`), `data/preprocessing.py` (`compute_qlike`) | QLIKE, MSE-var, MAE/RMSE on vol and annualised % scale, floored-count diagnostic, DM test with Bartlett/Newey–West at `q=h-1`. | No block bootstrap, no CI on QLIKE differences, no multiple-comparison control (F9). DM uses the normal approximation with no small-sample correction. |
| **Experiment tracking** | 🟡 Partial | `runs/*.parquet`, `reports/tables/*.md`, `reports/figures/*.png`, `configs/experiments.yaml` | Scripts write markdown tables, PNGs and prediction parquets. `get_environment_info()` and `get_git_commit_hash()` exist. | `configs/experiments.yaml` is **never read by any script**. No run IDs, no metric log, no `get_environment_info()` call site, no saved model checkpoints except one ONNX MLP. |
| **Dashboard** | ❌ Broken | `dashboard/app.py` | Streamlit multi-tab UI intended to show telemetry, leaderboard, conformal bands, VaR backtest. | Three `KeyError`s on the first render, wrong figure filename, and `streamlit` is not installed nor declared (F1). |
| **Hardware acceleration** | 🟡 Partial | `hardware/*.py` (detector, monitors, resource manager, benchmark harness), `scripts/benchmark_*.py`, `models/mlp_onnx.py` | CPU/GPU/NPU probing, thread policy, telemetry sampling, benchmark harness with CUDA sync, PyTorch→ONNX export, ONNX Runtime CPU/DirectML inference, Blackwell build upgrade, AMP/BF16. | NPU identity and TOPS are **hardcoded**, not probed (F13). "NPU" benchmark actually runs the DirectML EP, which may target the iGPU (F14). INT8 quantisation is discussed but not implemented. |
| **Live inference CLI** | ✅ Implemented & verified | `scripts/predict_live.py` | Fits HAR-RV on train, predicts the requested origin, emits point forecast, 3 conformal bands, 1-day VaR/ES and a regime label. | Regime thresholds hardcoded (F6). Uses only HAR-RV, not the best reported model. Re-trains on every invocation (~0.1 s, acceptable). |
| **Documentation** | 🟡 Partial | `README.md`, `AGENTS.md`, `DECISIONS.md`, `PROGRESS.md`, `docs/`, `reports/` | Strong: 21 design decisions, 7 hypothesis statements, per-phase theory notes, final report. | Version drift in `docs/sources.md`; "55 tests" badge wrong (68 exist); H4 contradiction (F3). |

---

## 2. Repository facts (verified)

| Fact | Value | Source |
|---|---|---|
| Tracked files | 109 | `git ls-files` |
| Python package modules | 22 under `src/indiafints/` | tree listing |
| Scripts | 14 under `scripts/` | tree listing |
| Test functions | **68** | `grep -c "^def test_"` |
| Test files | 11 (`+ conftest.py`, `__init__.py`) | `tests/` |
| CI workflow | none | no `.github/` |
| Raw data | `^NSEI` 4 619, `^NSEBANK` 4 634, `^INDIAVIX` 4 572 rows, 2008-01-01 → 2026-10-30 | `data/raw/*.parquet` |
| Aligned panel | 4 619 × 23 | `data/interim/aligned_daily.parquet` |
| Train / val / test | 2 869 / 498 / 1 187 rows, 65 features, 6 targets | `data/processed/*.parquet` |
| Split dates (realised) | 2008-03-28→2019-12-31 / 2020-01-01→2021-12-31 / 2022-01-03→2026-10-23 | index min/max |
| Checkpoints | 1 (`models/checkpoints/mlp_volatility.onnx`) | tree listing |
| Saved prediction sets | 3 (`runs/*_validation_preds.parquet`) | tree listing |
| Python | 3.12.13 (CPython MSC v.1944) | live probe |
| torch | 2.14.1+**cu130** (docs say cu126) | live probe |
| CUDA executable | **True**, CC (12, 0) | live probe |
| ONNX Runtime providers | `DmlExecutionProvider`, `CPUExecutionProvider` | live probe |
| Streamlit | **not installed** | live probe |

---

## 3. Defects and findings

Severity: **P0** = wrong output or unusable feature, **P1** = affects trust in results,
**P2** = quality/robustness, **P3** = missing scope. All are entered in
[operations/08_UPGRADING_THE_PROJECT.md](operations/08_UPGRADING_THE_PROJECT.md).

### F1 — Dashboard is broken (P0, ❌)
`dashboard/app.py` reads keys that the monitor classes do not produce:

| Line uses | Actual key from `get_summary()` | Source |
|---|---|---|
| `cpu_summary['process_memory_mb']` | `process_ram_rss_mb` | `hardware/cpu_monitor.py` |
| `gpu_summary["cuda_available"]` | `gpu_detected` | `hardware/gpu_monitor.py` |
| `gpu_summary['allocated_vram_mb']` | `vram_used_mib` | `hardware/gpu_monitor.py` |
| `gpu_summary.get('compute_capability')` | not provided | `hardware/gpu_monitor.py` |

Plus: `fig_var = Path("reports/figures/var_backtest_exceedances.png")` — the real file is
`var_backtest_breaches.png`. And `streamlit` appears in `Makefile` and the README but not in
`pyproject.toml` and is not installed, so `make dashboard` fails before Python executes.

**Consequence:** the only interactive artefact of Phase 8 cannot start. Anyone reading
`README.md` and running `make dashboard` gets `ModuleNotFoundError`.

### F2 — Split-boundary label leakage (P0, leakage)
`FeatureBuilder.build_raw_features` computes targets on the **entire** aligned series, then
`partition_splits` slices by date. Therefore the last 5 training rows (≈ 2019-12-25 …
2019-12-31) carry targets that are sums of returns from **January 2020** (validation period),
and the last 5 validation rows carry targets from **January 2022** (frozen test period).

- Magnitude: 5 of 2 869 train rows, 5 of 498 validation rows — small, but it is a real
  crossing of the R5 test lock in the label, not the features.
- Why the existing leakage tests miss it: `tests/test_no_leakage.py` verifies feature
  causality, target lookahead *within* a series, scaler isolation and trailing NaN. None of
  the five tests check that a split's labels stay inside the split.
- Correct fix: compute targets per split with a 5-row embargo, or drop the last 5 rows of
  each non-final split. One line in `partition_splits` plus a new test.

### F3 — Hypothesis H4 was redefined after pre-registration (P0, integrity)
`docs/hypotheses.md` pre-registers **H4 = time-series foundation models** (Chronos, TimesFM,
Moirai), with a falsification condition about DM significance. `reports/FINAL_REPORT.md`,
`README.md` and `PROGRESS.md` instead report **"H4 (Domain Realism) — CONFIRMED"**, with no
foundation-model experiment, no code, and no citation of a run.

This is exactly the kind of drift Rules R1/R3 forbid. The correct statement is: *H4 was not
tested; no foundation-model implementation exists.* Fixing it is a documentation change plus,
optionally, the experiment in
[implementation/09_FOUNDATION_MODELS.md](implementation/09_FOUNDATION_MODELS.md).

### F4 — EGARCH forecasts are non-deterministic (P1, reproducibility)
`GarchBaselineModel.predict` requests `method="simulation"` with `simulations=250` for
EGARCH. The `arch` simulation path draws from NumPy's global RNG and no seed is set anywhere
in the package. Re-running `make baselines` gives slightly different EGARCH QLIKE, MSE and DM
statistics each time. GARCH (analytic path) is deterministic.

Fix: `np.random.seed(...)` before forecasting, or pass a `random_state` where supported, and
record the seed in the run metadata. Document that EGARCH numbers are Monte-Carlo estimates.

### F5 — Silent median imputation inside `predict` (P1, correctness)
In `GarchBaselineModel.predict`, after reindexing the forecast table onto the evaluation
index:

```python
if aligned_preds.isna().any():
    median_val = cum_var_scaled.median()
    aligned_preds = aligned_preds.fillna(median_val)
```

Missing rows (typically the final evaluation date, where a 5-step forecast is unavailable)
are replaced with the **median forecast of the whole window**, without logging. Metrics are
therefore computed on partly fabricated forecasts. Fix: return `NaN`, exclude those rows
explicitly, and report `n_evaluated`.

### F6 — Three different regime definitions (P1, consistency)
| Where | Definition |
|---|---|
| `regimes/detector.py` | Train quantiles 0.333/0.667 of India VIX **plus** `drawdown_20d < -0.10` → turbulent |
| `run_uncertainty_experiments.py` | `np.nanpercentile(X_train[vix], 33.33/66.67)`, **no** drawdown condition, first VIX-matching column |
| `predict_live.py` | **Hardcoded** `15.90` / `21.03` |

Results labelled "Turbulent" in Phase 6 and Phase 7 are therefore not the same population, and
`predict_live.py` silently drifts if features are rebuilt. Fix: one `RegimeDetector` instance
persisted to JSON and loaded everywhere.

### F7 — Fabricated deep-model predictions for the first 29 rows (P1, evaluation)
`DeepVolatilityModel.predict` cannot form a 30-day window for the first `lookback-1` rows, so
it prepends `np.median(log_preds)` repeated. Those fabricated values are returned as if they
were forecasts and enter `evaluate_forecasts`. On the 498-row validation set that is ~6% of
the evaluated sample.

Fix: return the true length with leading `NaN`, then evaluate on the intersection, and report
`n_evaluated` per model.

### F8 — H5 verdict is not a test (P2, inference)
`evaluate_regimes` sets `h5_supported = rho < 0.90` where `rho` is the Spearman correlation of
model ranks between calm and turbulent regimes. The reported value is `ρ = +0.385`,
`p = 0.217`. Two problems: (a) 0.90 is an arbitrary threshold not derived from H5's stated
falsification condition ("a single model dominates all regimes"); (b) with 12 models the test
has very low power, and a non-significant ρ is being read as *support* for a hypothesis about
ranking changes. A defensible design uses per-regime DM tests or a rank-inversion statistic
with a permutation null. See [research/07_STATISTICAL_INFERENCE.md](research/07_STATISTICAL_INFERENCE.md).

### F9 — No multiple-comparison or interval control (P2, inference)
Seven hypotheses, 12 models, dozens of pairwise DM tests at α = 0.05, reported without
family-wise correction or confidence intervals. The "p = 0.0082 confirms H1" style of claim
should be accompanied by a block-bootstrap CI for the QLIKE difference.

### F10 — `pyproject.toml` is missing runtime dependencies (P1, packaging)
Declared: numpy, pandas, scipy, yfinance, pyyaml, matplotlib, seaborn, rich, typer, pyarrow,
statsmodels, arch, scikit-learn, lightgbm.

Imported by the package but **not declared**: `torch` (`models/deep_models.py`,
`models/mlp_onnx.py`), `onnx`, `onnxruntime` (`models/mlp_onnx.py`), `psutil`
(`hardware/*.py`), `threadpoolctl` (optional, guarded), `streamlit` (`dashboard/app.py`),
`pytest-cov` is declared but no coverage config exists.

A fresh `uv pip install -e ".[dev]"` therefore cannot run Phase 5, the ONNX export,
the hardware modules, or the dashboard. `uv.lock` happens to contain them, which is why the
current venv works — that is luck, not specification.

### F11 — Documentation version drift (P2)
`docs/sources.md` records torch `2.14.1+cu126`, numpy `2.4.2`, pandas `3.0.1`, scipy
`1.17.1`, statsmodels `0.14.6`, yfinance `1.2.0` and states CUDA falls back to CPU. Actual
installed: torch `2.14.1+cu130` (CUDA **works**, CC 12.0), numpy `2.5.4`, pandas `3.1.0`,
scipy `1.18.1`, statsmodels `0.15.0`, yfinance `1.7.0`. `README.md` advertises "55 tests";
there are 68.

### F12 — Config files that nothing reads (P2)
- `configs/models.yaml`: `garch.dist: skewt`, `p/q`, `har_rv.lags` — none consumed; scripts
  construct models with literals (`StudentsT`, `[1,5,22]` implicit in code).
- `ml_models.ridge.alphas` grid — never searched.
- `configs/experiments.yaml` — no script loads it. Experiment IDs there are decorative.
- `configs/features.yaml` `transformations.winsorize: false` — not implemented at all.
- `configs/data.yaml` `provider.fallback: csv` — never used.

### F13 — Hardware detector hardcodes identity data (P1, Rule R1 risk)
`HardwareDetector.detect_amd_npu` assigns
`pci_id = "PCI\\VEN_1022&DEV_17F0"` and `tops = 50` unconditionally when *any* Windows device
name matches `NPU|Compute Accelerator`. It does not read the PCI ID, the TOPS rating, or the
driver provider from the device. `detect_cpu` similarly infers "Zen 5" from the substring
`"AI 7"` in the CPU name, and `detect_nvidia_gpu` derives the architecture family from the
compute capability using hand-written branches.

Consequence: the "hardware report" in `reports/optimization/hardware_report.json` contains
values that were typed rather than measured. They happen to be correct for this machine, but
the code would report the same numbers on a different one. Fix: parse `Win32_PnPEntity`
`DeviceID`, drop the TOPS field or mark it "vendor nominal".

### F14 — "NPU inference" is actually DirectML inference (P1)
The benchmark in `scripts/benchmark_amd_npu.py` selects `DmlExecutionProvider`. DirectML is a
Windows hardware-abstraction layer that dispatches to *a* DirectML device — in practice the
Radeon 860M iGPU unless an NPU-specific driver exposes the XDNA device. `VitisAIExecutionProvider`
is **not installed** (`ort.get_available_providers()` returns only
`['DmlExecutionProvider', 'CPUExecutionProvider']`). There is no evidence in the repository that
any kernel executed on the NPU.

The honest statement: *DirectML-accelerated ONNX inference was measured (3.44 µs/sample,
290 668 samples/s); NPU execution is unverified, and DirectML was slower than the CPU EP for
this batch* (1.713 ms vs 0.085 ms). The 50-TOPS figure is a vendor rating, not a measurement.

### F15 — HAR components: means, partial windows, unit mismatch (P2, numerics)
`HarRvModel._extract_har_features` builds
`rv_d = r²_t`, `rv_w = mean(r²_{t-4..t})`, `rv_m = mean(r²_{t-21..t})` using
`rolling(..., min_periods=1)`.

- Corsi's HAR uses **realised variance averages**; here they are averages of squared daily
  returns, which is a noisier proxy (acknowledged in `DECISIONS.md` D4).
- The regression target is a 5-day **sum** (`RV_{t,t+5}`), so the coefficients are not on the
  same scale as the predictors. The intercept absorbs it, but the reported `β_d, β_w, β_m` are
  not comparable with textbook HAR coefficients.
- `min_periods=1` makes the first ~22 rows use 1–4 day windows as if they were 5- or 22-day
  windows. Those rows are in the training set.

### F16 — Model-fidelity deviations (P2)
- `PatchTSTVolatilityNet` flattens `(batch, input_dim × num_patches × d_model)` into a single
  linear head. True PatchTST is **channel-independent**: one shared head applied per channel,
  predictions then aggregated. This variant mixes channels at the head, so it is a
  patch-based Transformer, not PatchTST.
- `iTransformerVolatilityNet` embeds each variate with `Linear(lookback → d_model)` and attends
  across variates — structurally close to the paper — but omits the paper's per-variate
  instance normalisation and the FFN/head design.
- All deep models train with `nn.MSELoss()` on log-RVOL. The project's narrative that
  financial accuracy "requires QLIKE alignment" is not reflected in any training loop.
- `deep_models.py` sets `torch.backends.cuda.matmul.allow_tf32 = True` at **import time**
  (process-global side effect).

### F17 — Risk metrics are Gaussian and ES is unbacktested (P2)
`compute_var_es` assumes zero-mean Gaussian daily returns with `σ²_daily = RV_5d / 5`.
Overlapping 5-day targets are treated as independent 1-day variance, tail shape is ignored,
and the mean is assumed zero. `kupiec_pof_test`/`christoffersen_cc_test` then reject the
result on the *conservative* side (1.685% vs 5%, 0.337% vs 1%). No ES backtest (Acerbi–Szekely)
exists, although H7's falsification mentions ES.

### F18 — Conformal guarantees are overstated in prose (P2)
`RollingConformalPredictor` recomputes the quantile from a 252-score buffer that ingests
realised test outcomes as they arrive. That is a legitimate *online* procedure, but:
- The finite-sample `⌈(n+1)(1−α)⌉/n` guarantee applies to **exchangeable** calibration data.
  Rolling windows over a heteroskedastic series are not exchangeable; coverage here is
  empirical, not guaranteed.
- `run_uncertainty_experiments.py` declares H6 supported if empirical ≥ nominal − 5 pp, and
  the 90% split-conformal result is 86.2% — inside a tolerance the repo itself calls a failure
  in `DECISIONS.md` D20 ("systematically degraded").
- `CoverageMode = Literal["split", "rolling"]` is defined and never used.

### F19 — Test coverage gaps (P2)
68 tests, all passing per the last recorded run (`68 passed, 2 warnings in 18.50s`). What they
cover is good: leakage (5), QLIKE properties, conformal invariants, Kupiec/Christoffersen
behaviour, validator edge cases, hardware probing. What is **not** covered:

- `dashboard/app.py` (would have caught F1)
- `scripts/predict_live.py`, all `run_*.py` pipelines
- split-boundary label containment (would have caught F2)
- determinism of EGARCH (would have caught F4)
- ONNX export ↔ PyTorch numerical equivalence
- `DeepVolatilityModel` prediction-length alignment (would have caught F7)
- any CI workflow

Hardware tests assert only `isinstance(..., bool)` on a specific machine, so they pass
trivially and would not detect F13.

### F20 — Scope that does not exist (P3)
Requested/implied by the research plan, absent from `src/`:

| Item | Status |
|---|---|
| HMM regime model (forward–backward, Viterbi) | 📋 absent |
| CUSUM / Bayesian online change-point detection | 📋 absent |
| Quantile regression / pinball loss | 📋 absent |
| Bayesian models (priors, posteriors, MCMC) | 📋 absent |
| Foundation models (Chronos, TimesFM, Moirai) | 📋 absent |
| Walk-forward / expanding-window retraining | 📋 absent |
| SHAP attributions | 📋 absent |
| INT8 quantisation, calibration dataset | 📋 absent |
| ES backtest (Acerbi–Szekely) | 📋 absent |
| Volatility targeting / portfolio experiments | 📋 absent |

---

## 4. Data-leakage review (R4 / R5)

| Vector | Verdict | Evidence |
|---|---|---|
| Features using future information | **Clean** | `build_return_features` uses `shift(k≥0)`; `build_volatility_features` uses `rolling`/`ewm` backwards only; `build_cross_asset_features` uses contemporaneous and lagged values. `tests/test_no_leakage.py::test_leakage_1` and `::test_leakage_5` prove perturbation invariance. |
| Target lookahead | **Clean** | `compute_future_sum` shifts by −1 after a reversed rolling sum; `test_leakage_2` verifies `RV_t` = Σ r²_{t+1..t+5} and that perturbing `r_t` does not change it. |
| Scaler fitted on val/test | **Clean** | `RobustTrainScaler.fit(X_train)` only; `test_leakage_3` verifies parameters are unaffected by extreme test values. |
| Regime thresholds fitted on val/test | **Clean in Phase 6** (train quantiles) / **Dirty in `predict_live.py`** (hardcoded constants, not fitted at all — not leakage but stale). |
| Conformal calibration using test data | **By construction** for rolling conformal (uses realised outcomes up to *t−1* only). Not leakage, but makes coverage non-guaranteed — see F18. |
| Split-boundary labels | **Leaks 5 days** | F2. |
| Model selection on test | **Clean** — all scripts select on validation; the test split is only read in Phase 7/`predict_live.py`. Caveat: H6/H7 were evaluated on test *after* Phase 5 results were known, and the tolerance/thresholds in `run_uncertainty_experiments.py` were chosen with knowledge of the validation outcome. That is a mild garden-of-forking-paths risk, worth disclosing. |
| Hyper-parameter tuning | **None performed** — so no tuning leakage, but also no tuned baseline (F12). |
| Data snooping across 7 hypotheses | Not corrected (F9). |

---

## 5. Performance and memory findings

Measured values from `reports/optimization/*.csv` (recorded 2026-11-03, same machine):

| Workload | Device | Time | Notes |
|---|---|---|---|
| Parquet load (train+val+test) | CPU | 0.0389 s | 4 554 rows, 102.9 MB RSS |
| Feature build (65 features, 4 619 rows) | CPU | 0.0087 s | 133.3 MB |
| HAR-RV fit + predict | CPU | 0.0043 s | statsmodels OLS |
| GARCH(1,1)-t fit + predict | CPU | 0.0402 s | dominates econometric time |
| EGARCH fit + 100 sim predicts | CPU | 0.0552 s | 250 paths |
| LightGBM 200 trees, 65 features | CPU | 0.0643 s | |
| LSTM 25 epochs | CPU 8 threads | **11.84 s** | 940 MB RSS |
| LSTM 25 epochs | RTX 5060 + BF16 | 10.65 s | 0.91× — **no gain** |
| PatchTST 25 epochs | CPU | 195.93 s | |
| PatchTST 25 epochs | RTX 5060 + BF16 | 18.38 s | 10.66× |
| iTransformer 25 epochs | CPU | 50.51 s | |
| iTransformer 25 epochs | RTX 5060 + BF16 | 14.97 s | 3.37× |
| Rolling conformal, 1 187 obs | CPU | 0.0564 s | |
| Kupiec+CC backtest | CPU | 0.14 ms | |

CPU thread scaling (`cpu_memory_benchmarks.csv`): 1→0.3054 s, 2→0.1742, 4→0.1266,
**8→0.1072 (best)**, 16→0.1499. 16 threads is 40% slower than 8 — real, reproducible
oversubscription on this 8-core/16-thread part. That justifies `ExecutionPolicy.max_cpu_threads = 8`.

Memory observations:
- Peak RSS ~940 MB for LSTM, ~2.1 GB for PatchTST on CPU. Comfortable in 16 GB.
- Peak VRAM: 85 MB (LSTM), 242 MB (PatchTST), 74 MB (iTransformer) — the model, not the GPU,
  is the bottleneck. GPU is idle-bound at batch 32; larger batches or bigger models are where
  a 5060 would pay off.
- `FeatureBuilder.build_raw_features` concatenates three DataFrames; the temporary copy is
  negligible at 4 619 rows but would matter at intraday scale.

GPU utilisation problems: only LSTM fails to benefit from the GPU, because 2 869 samples ×
30 × 12 features is ~1.03 M input scalars — kernel launch overhead exceeds arithmetic. This is
expected and should be stated as a *result*, not a bug.

---

## 6. Dependency and environment findings

| Item | Observation |
|---|---|
| Blackwell sm_120 | Resolved: `torch 2.14.1+cu130` executes real kernels (verified live: `torch.zeros(1, device="cuda") + 1` returns 1.0). The `+cu126` wheel referenced everywhere in the repo cannot. **`docs/sources.md` and `reports/optimization/codebase_audit.md` are now out of date on this point.** |
| `is_cuda_executable()` | Good defensive design: probes with a real op instead of trusting `is_available()`. Keep it. |
| Windows SmartAppControl | Still active; blocked `sklearn.ensemble._hist_gradient_boosting._binning` historically. Workarounds: lazy imports in `ml_models.py`, skip fixture in `tests/conftest.py`. This is a machine-policy problem, not a code problem — do not "fix" it by removing the guard. |
| `pandas 3.1.0` | Copy-on-Write semantics. The code's chained assignments are fine, but `df["col"].replace(0, np.nan)` inside `cross_asset.py` returns a copy — used correctly as a value, so OK. |
| `yfinance 1.7.0` | API drift risk: `auto_adjust=False` is passed explicitly (good). MultiIndex flattening is handled. |
| `onnxruntime 1.24.4` (DirectML) | `onnxruntime-directml` replaces the CPU wheel; both EPs coexist in `get_available_providers()`. |
| `streamlit` | Missing (F1). |
| `typer` | Declared dependency, never imported anywhere. |
| `pytest-cov` | Declared, no `--cov` config, no coverage baseline. |

---

## 7. Mathematical correctness review

| Item | Verdict | Note |
|---|---|---|
| Log returns | ✅ | `np.log(P_t/P_{t-1})`, guarded against non-positive prices, additivity tested. |
| QLIKE | ✅ | `ln h + y/h` (Patton 2011 form), floored at 1e-8, minimum-at-truth and asymmetry tested. Note `compute_qlike` returns the mean including the constant `−1`; comparisons are unaffected. |
| RV target alignment | ✅ (within series) | `compute_future_sum` is correct; the last `h` rows are NaN (tested). Boundary handling is F2. |
| Parkinson / Garman–Klass | ✅ | Formulas match the standard estimators; no overnight-gap correction applied. |
| Duan smearing | ✅ | `E[exp(2e)]` computed on training residuals; applied identically in HAR, linear, tree and deep models. Correctly corrects `E[exp(2y)]`, not `exp(2E[y])`. |
| 5-day GARCH aggregation | ✅ | Sums the `h.1…h.5` variance columns (analytic recursion); EGARCH via simulation. Rescaling by 100 and back by 1e4 is correct. |
| EGARCH specification | ✅ | Delegated to `arch`; asymmetric term present. |
| HAR specification | 🟡 | Means instead of sums, partial windows, scale mismatch — F15. |
| DM test | 🟡 | Correct sign convention (positive stat ⇒ model A worse), Bartlett kernel at `q = h−1 = 4`, normal approximation. No small-sample correction; no HAC lag selection. |
| Kupiec POF | ✅ | Correct LR formula and χ²(1). |
| Christoffersen CC | ✅ | Correct transition-count LR, χ²(1) for independence, χ²(2) for joint. |
| Conformal quantile | ✅ | `⌈(n+1)(1−α)⌉/n` finite-sample correction implemented and clipped at 1. |
| VaR/ES Gaussian | 🟡 | Correct under its own assumptions; assumptions violate fat tails and overlap — F17. |
| Annualisation | ✅ | `sqrt(252/5)` used consistently for 5-day → annual; `sqrt(252)` for daily. |
| Sharpe/return metrics | n/a | Not implemented. |

---

## 8. What the project genuinely establishes

To keep the audit honest in the other direction — these claims are supported by code that
exists and by saved outputs:

1. A **leak-free, chronologically split** daily Indian equity panel (2008–2026) with 65 causal
   features and a correctly constructed 5-day realised-variance target, verified by five
   adversarial tests.
2. Econometric, linear, tree and sequence models all evaluated on the same frozen validation
   window with the same proxy-robust loss and a HAC-corrected pairwise test.
3. A demonstrative result that on ~2.9 k daily observations, **shallow gradient boosting beats
   sequence Transformers** (PatchTST p = 0.0108, iTransformer p = 0.0281 vs LightGBM), which is
   consistent with the small-sample regime of the literature.
4. A working **rolling conformal** interval procedure with empirical coverage within ~1 pp of
   nominal on 1 187 out-of-sample days.
5. A **measured** heterogeneous-hardware profile: 8-thread CPU policy (2.85× vs single thread),
   10.66× PatchTST speedup on the RTX 5060 with BF16 AMP, and a DirectML ONNX path that is
   numerically identical (QLIKE −6.2746 both EPs) but slower than CPU at batch 498.

What it does **not** establish: foundation-model performance (H4), HMM/change-point regimes,
ES adequacy, or anything about true intraday realised variance (only close-to-close proxies).

---

## 9. Priority summary

| Priority | Items |
|---|---|
| **P0 — fix before trusting anything** | F1 dashboard, F2 boundary leakage, F3 H4 claim |
| **P1 — reliability** | F4 EGARCH determinism, F5 median imputation, F6 regime drift, F7 padded predictions, F10 missing dependencies, F13 hardcoded hardware, F14 NPU mislabelling |
| **P2 — quality** | F8, F9, F11, F12, F15, F16, F17, F18, F19 |
| **P3 — scope** | F20 (HMM, change-point, quantile regression, Bayesian, foundation models, walk-forward, SHAP, INT8, ES backtest, volatility targeting) |

Detailed remediation with steps, tests and acceptance criteria:
[operations/08_UPGRADING_THE_PROJECT.md](operations/08_UPGRADING_THE_PROJECT.md).
