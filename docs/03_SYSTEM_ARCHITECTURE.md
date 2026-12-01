# 03 — SYSTEM ARCHITECTURE

All diagrams here describe the **current implementation**. Anything proposed is labelled
`[PROPOSED]` and drawn with dashed edges. Every box names the module that implements it, or
says "absent".

---

## 1. End-to-end view

```mermaid
flowchart TD
    subgraph L0["Layer 0 — external"]
        Y["Yahoo Finance<br/>^NSEI ^NSEBANK ^INDIAVIX"]
        NSE["NSE India CSV<br/>(manual download)"]
    end

    subgraph L1["Layer 1 — ingestion · scripts/download_data.py"]
        P["data/providers.py<br/>YahooProvider · CsvImportProvider"]
        M["data/raw/manifest.json<br/>SHA-256 per file"]
        RAW[("data/raw/*.parquet")]
    end

    subgraph L2["Layer 2 — quality · scripts/validate_data.py"]
        V["data/validation.py<br/>DataValidator · ValidationReport"]
        Q["reports/tables/data_quality.md"]
    end

    subgraph L3["Layer 3 — alignment"]
        A["data/alignment.py<br/>align_and_clean()"]
        AL[("data/interim/aligned_daily.parquet<br/>4619 × 23")]
    end

    subgraph L4["Layer 4 — features & targets · scripts/build_features.py"]
        FR["features/returns.py"]
        FV["features/volatility.py"]
        FC["features/cross_asset.py"]
        FB["features/builder.py<br/>FeatureBuilder"]
        FT["targets/realised_volatility.py<br/>compute_target_dataset()"]
        SC["RobustTrainScaler<br/>fit on TRAIN only"]
    end

    subgraph L5["Layer 5 — frozen splits"]
        PR[("data/processed/<br/>train 2869 · val 498 · test 1187<br/>features_raw / features_scaled / targets")]
    end

    subgraph L6["Layer 6 — models"]
        HB["models/har.py<br/>HarRvModel"]
        GB["models/garch.py<br/>GarchBaselineModel · GJRGarchModel"]
        MB["models/ml_models.py<br/>LinearVolatilityModel · TreeVolatilityModel"]
        DB["models/deep_models.py<br/>DeepVolatilityModel"]
        OB["models/mlp_onnx.py<br/>CompactVolatilityMLP · OnnxVolatilityModel"]
    end

    subgraph L7["Layer 7 — evaluation"]
        EV["models/evaluation.py<br/>evaluate_forecasts · diebold_mariano_test"]
        RUN[("runs/*_validation_preds.parquet")]
        TAB[("reports/tables/*.md")]
        FIG[("reports/figures/*.png")]
    end

    subgraph L8["Layer 8 — conditioning & uncertainty"]
        RD["regimes/detector.py<br/>RegimeDetector"]
        RE["regimes/evaluation.py<br/>evaluate_regimes"]
        CP["uncertainty/conformal.py<br/>SplitConformalPredictor · RollingConformalPredictor"]
        RK["uncertainty/risk_metrics.py<br/>compute_var_es · kupiec_pof_test · christoffersen_cc_test"]
    end

    subgraph L9["Layer 9 — presentation"]
        CLI["scripts/predict_live.py"]
        DASH["dashboard/app.py<br/>BROKEN"]
        REP["reports/FINAL_REPORT.md"]
    end

    Y --> P; NSE --> P
    P --> M; P --> RAW
    RAW --> V
    V --> Q
    V --> A
    A --> AL
    AL --> FB
    FR --> FB; FV --> FB; FC --> FB
    FB --> FT
    FB --> SC
    FT --> PR; SC --> PR
    PR --> HB; PR --> GB; PR --> MB; PR --> DB; PR --> OB
    HB --> EV; GB --> EV; MB --> EV; DB --> EV; OB --> EV
    EV --> RUN; EV --> TAB; EV --> FIG
    RUN --> RE
    PR --> RD
    RD --> RE
    RE --> TAB
    PR --> CP; RUN --> CP
    CP --> TAB; CP --> FIG
    PR --> RK; RUN --> RK
    RK --> TAB; RK --> FIG
    RUN --> CLI; PR --> CLI; RD --> CLI
    TAB --> DASH; FIG --> DASH
    TAB --> REP
```

### Layer map

| Layer | Files | Input | Output | Depends on |
|---|---|---|---|---|
| 0 External | — | HTTP / manual CSV | raw frames | network |
| 1 Ingestion | `data/providers.py`, `scripts/download_data.py` | ticker, dates | parquet + manifest | yfinance, pandas, pyarrow |
| 2 Quality | `data/validation.py`, `scripts/validate_data.py` | raw parquet | markdown report | pandas, numpy |
| 3 Alignment | `data/alignment.py` | target frame + covariates | 23-column panel | pandas |
| 4 Features/targets | `features/*.py`, `targets/*.py` | aligned panel | 65 features, 6 targets | numpy, pandas |
| 5 Splits | `features/builder.py` | features + targets + `configs/split.yaml` | 9 parquet files | pandas |
| 6 Models | `models/*.py` | processed parquet | fitted objects / arrays | statsmodels, arch, sklearn, lightgbm, torch, onnxruntime |
| 7 Evaluation | `models/evaluation.py` | predictions + truth | metrics, DM p-values, tables | scipy, numpy |
| 8 Conditioning | `regimes/`, `uncertainty/` | predictions, targets, VIX | rankings, intervals, VaR | numpy, pandas, scipy |
| 9 Presentation | `scripts/predict_live.py`, `dashboard/app.py` | everything saved | CLI text, UI | rich, streamlit |

---

## 2. Component detail

### 2.1 Ingestion — ✅ `data/providers.py`

- `DataProvider` (ABC): `fetch(ticker, start, end) -> DataFrame`, `describe() -> dict`.
- `YahooProvider.fetch`: `yf.download(..., auto_adjust=False)`, flattens MultiIndex columns,
  enforces `Open/High/Low/Close/Volume`, strips timezone, sorts, writes
  `data/raw/{TICKER}_{start}_{end}.parquet`, computes SHA-256, appends to `manifest.json`.
- `CsvImportProvider.fetch`: globs `*{ticker}*.csv`, capitalises columns, finds a `Date`
  column, filters to range. **Not called by any pipeline.**
- `scripts/download_data.py::run_pipeline` orchestrates: download primary + covariates →
  validate each → write `reports/tables/data_quality.md` → `align_and_clean` → write
  `data/interim/aligned_daily.parquet` → 6 EDA figures via `visualisation/eda.py`.

Notable: validation results are written but **do not gate execution**. A FAILED report still
produces aligned data.

### 2.2 Quality — ✅ `data/validation.py`

`DataValidator.validate(df, ticker)` → `ValidationReport(findings=[ValidationFinding(...)])`.
Checks, in code order: empty frame; duplicate index; monotonic index; non-positive prices;
OHLC consistency (Low ≤ Open/Close/High, High ≥ Open/Close); stale runs ≥ `max_stale_days`;
zero/missing volume (INFO unless disallowed); calendar gaps > `calendar_gap_days`; |log return|
> `extreme_return_threshold`. `is_valid` is `not any(severity == "ERROR")`.

### 2.3 Alignment — ✅ `data/alignment.py::align_and_clean`

Target index is the authority. For each covariate column:
- `Open/High/Low/Close` → `reindex(base).ffill(limit=max_ffill_days)` plus a boolean
  `*_is_stale` column marking rows that were filled.
- anything else (volume) → `reindex(base)`, no fill.

No backfill anywhere — that is the R4 enforcement point. Consequence: the panel starts where
India VIX starts (2008-03-03), and features needing 60-day windows start 2008-03-28.

### 2.4 Features — ✅ `features/`

`FeatureBuilder.build_raw_features(aligned_df) -> (X, y)` calls, in order:
`compute_log_returns` → `build_return_features` → `build_volatility_features` →
`build_cross_asset_features` → `pd.concat` → `compute_target_dataset`. Metadata
(`FeatureMetadata`: name, group, `available_at="t_close_1530_IST"`, description) is recorded per
column and dumped to `data/processed/feature_metadata.json`.

65 columns split as: returns block (≈ 27), volatility block (≈ 27), cross-asset block (≈ 11).
Exact enumeration: [implementation/03_FEATURE_ENGINEERING.md](implementation/03_FEATURE_ENGINEERING.md).

### 2.5 Targets — ✅ `targets/realised_volatility.py`

`compute_future_sum(series, h)` reverses the series, takes a rolling sum, reverses back, then
`shift(-1)` — this yields $\sum_{i=1}^{h} x_{t+i}$ and leaves the last `h` rows `NaN`.
`compute_target_dataset` emits RV, RVOL, log-RVOL, annualised RVOL, Parkinson RV, Garman–Klass RV.

### 2.6 Splits — 🟡 `FeatureBuilder.partition_splits`

Joins features and targets, `dropna()`, slices by `configs/split.yaml` dates, fits
`RobustTrainScaler` on `X_train` only, transforms all three. Returns a nested dict
`{split: {"X_raw","X_scaled","y"}}`. **Boundary labels cross splits** — audit F2.

### 2.7 Models

All models implement `models/base.py::VolatilityModel`:

```python
class VolatilityModel(ABC):
    def fit(self, X, y) -> "VolatilityModel": ...
    def predict(self, X) -> np.ndarray:      # always variance scale, > 0
    def get_params(self) -> dict: ...
```

The **contract** — `predict` returns cumulative 5-day variance on the variance scale — is the
single most important architectural decision: it lets the evaluation layer treat every model
identically, including the ones that model log-RVOL internally.

| Class | File | Internal scale | Back-transform |
|---|---|---|---|
| `HarRvModel(mode="variance")` | `har.py` | variance OLS | none |
| `HarRvModel(mode="log")` | `har.py` | log-RVOL OLS | `exp(2ŷ)·s` |
| `GarchBaselineModel` / `GJRGarchModel` | `garch.py` | conditional variance | sum h.1…h.5, ÷10⁴ |
| `LinearVolatilityModel` | `ml_models.py` | log-RVOL | `exp(2ŷ)·s` |
| `TreeVolatilityModel` | `ml_models.py` | log-RVOL | `exp(2ŷ)·s` |
| `DeepVolatilityModel` | `deep_models.py` | log-RVOL, sequences | `exp(2ŷ)·s` |
| `OnnxVolatilityModel` | `mlp_onnx.py` | log-RVOL, ONNX graph | `exp(2ŷ)·s` |

`s` is Duan's smearing factor $\frac1N\sum e^{2e_i}$ from training residuals, computed in
every model's `fit`.

Device selection (`DeepVolatilityModel.__init__`): `is_cuda_executable()` probes a real CUDA op;
on failure → CPU. AMP dtype from compute capability: ≥ 8 → `bfloat16`, 7 → `float16` +
`GradScaler`, else FP32.

### 2.8 Evaluation — ✅ `models/evaluation.py`

`evaluate_forecasts(y_true_var, y_pred_var)` → `{qlike, mse_var, mae_vol, rmse_vol,
mae_vol_annual_pct, rmse_vol_annual_pct, floored_count}`.
`diebold_mariano_test(y, pred_a, pred_b, loss, h)` → `(stat, p)` with Bartlett weights at
`q = h − 1`. Positive stat ⇒ model A has higher loss.

### 2.9 Regimes — 🟡 `regimes/`

`RegimeDetector.fit(train_vix)` stores 33.3 / 66.7 % quantiles; `classify(vix, drawdown)` labels
`calm` / `normal` / `turbulent` (turbulent if VIX ≥ high threshold **or** drawdown < −10 %).
`evaluate_regimes(preds_dict, y_true_var, regimes)` returns per-regime metric lists, per-regime
rankings, calm-vs-turbulent Spearman, and a boolean `h5_supported`.

### 2.10 Uncertainty — 🟡 `uncertainty/`

`SplitConformalPredictor(alpha)`: `calibrate(y_cal_log, yhat_cal_log)` stores
$\hat q$ at level $\lceil (n+1)(1-\alpha)\rceil/n$; `predict_interval` returns
$[\exp(2(\hat y-\hat q)), \exp(2(\hat y+\hat q))]$ on the variance scale; `coverage` computes
empirical coverage.
`RollingConformalPredictor(alpha, window)`: `predict_rolling` walks the test set, re-estimating
$\hat q$ from a trailing buffer that absorbs realised scores one step behind, returning a
DataFrame `[lower_rv, upper_rv, q_used]`; `coverage_from_df` scores it.

### 2.11 Risk — 🟡 `uncertainty/risk_metrics.py`

`compute_var_es(rv_5d, levels)` → σ_daily = √(RV₅/5); VaR = σ·z, ES = σ·φ(z)/(1−p).
`kupiec_pof_test`, `christoffersen_cc_test` (transition counts n00…n11), `compute_violations`.

### 2.12 Presentation

`scripts/predict_live.py` reloads processed parquets, fits HAR-RV (variance mode), predicts the
requested origin, builds three rolling-conformal bands, converts to VaR/ES, labels the regime
with **hardcoded** thresholds, prints a fixed-width block.
`dashboard/app.py` is intended to show telemetry, benchmark CSVs, the conformal figure and the
VaR figure; it raises `KeyError` before rendering (F1).

---

## 3. Control flow for a single research run

```mermaid
sequenceDiagram
    participant U as you
    participant DL as download_data.py
    participant BF as build_features.py
    participant RB as run_baselines.py
    participant RM as run_ml_experiments.py
    participant RD as run_deep_experiments.py
    participant RR as run_regime_experiments.py
    participant RU as run_uncertainty_experiments.py
    participant FS as data/ + runs/ + reports/

    U->>DL: make download
    DL->>FS: raw parquet + manifest + data_quality.md + 6 EDA figures + aligned_daily
    U->>BF: make features
    BF->>FS: 9 processed parquets + feature_metadata.json
    U->>RB: make baselines
    RB->>FS: phase3 table, baselines_validation_preds.parquet, figure
    U->>RM: make ml
    RM->>FS: phase4 tables (H1, H2), ml_validation_preds.parquet, 2 figures
    U->>RD: make deep
    RD->>FS: phase5 table, deep_validation_preds.parquet, figure
    U->>RR: make regimes
    RR->>FS: reads the 3 pred parquets -> phase6 table + rank figure
    U->>RU: make uncertainty
    RU->>FS: reads preds + test parquets -> phase7 tables
    U->>RU: make figures
    RU->>FS: conformal + VaR figures
```

Ordering constraints, hard:
`download → validate → align → features → (baselines, ml, deep in any order) → regimes → uncertainty`.

---

## 4. Where state lives

| State | Location | Written by | Read by |
|---|---|---|---|
| Raw prices + hashes | `data/raw/*.parquet`, `manifest.json` | `YahooProvider` | validation, alignment |
| Aligned panel | `data/interim/aligned_daily.parquet` | `download_data.py` | `build_features.py` |
| Feature/target splits | `data/processed/*.parquet` | `build_features.py` | all `run_*.py`, `predict_live.py`, benchmarks |
| Feature provenance | `data/processed/feature_metadata.json` | `build_features.py` | (nothing — documentation artefact) |
| Predictions | `runs/*_validation_preds.parquet` | `run_baselines/ml/deep` | `run_regime_experiments.py`, `run_uncertainty_experiments.py` |
| Tables | `reports/tables/*.md` | every `run_*.py` | `FINAL_REPORT.md`, dashboard |
| Figures | `reports/figures/*.png` | scripts | dashboard, README |
| Benchmarks | `reports/optimization/*.csv` | `benchmark_*.py` | dashboard |
| Model artefacts | `models/checkpoints/mlp_volatility.onnx` | `benchmark_amd_npu.py` | `OnnxVolatilityModel` |
| Seeds / git / env | *nowhere* | `get_environment_info()` exists but is never called | — |

**There is no run registry.** No run IDs, no metric log, no config snapshot per run. That is the
largest gap in reproducibility after F4. Design in
[implementation/15_EXPERIMENT_TRACKING.md](implementation/15_EXPERIMENT_TRACKING.md).

---

## 5. Implemented vs proposed architecture

| Capability | Current | Proposed target |
|---|---|---|
| Data update | full re-download | incremental append with manifest diff |
| Validation | report only | hard gate + repair policy |
| Splits | one static split | purged walk-forward generator |
| Models | 9 classes | + XGBoost, TCN, HMM, foundation wrapper |
| Evaluation | QLIKE + DM | + block bootstrap CI, SPA test |
| Uncertainty | split + rolling conformal | + ACI, Mondrian by regime, quantile regression |
| Risk | Gaussian VaR/ES | + ES backtest, volatility targeting backtest |
| Tracking | files only | run registry (JSON per run: seed, git sha, data hash, config, metrics) |
| Presentation | broken Streamlit | static HTML report *or* fixed Streamlit |
| Hardware | probe + benchmark | probe → policy → persisted device map |

---

## 6. Architecture-level risks

1. **Implicit ordering.** `run_regime_experiments.py` reads files produced by three earlier
   scripts. Deleting `runs/` makes it fail with `FileNotFoundError` and no helpful message.
2. **Duplicated constants.** Regime thresholds exist in three places (F6); feature lists exist
   both in `configs/features.yaml` and as defaults inside `features/*.py`.
3. **Global state.** `deep_models.py` mutates global torch flags on import;
   `ResourceManager.__init__` mutates environment variables for the whole process.
4. **No interface for the panel.** Alignment produces 23 columns whose names
   (`target_close`, `banknifty_close`, `indiavix_close`) are string-matched in three modules.
   Renaming a column silently drops features instead of raising.
5. **Two sources of truth for the split.** `configs/split.yaml` dates vs the realised index
   bounds; `dropna` shifts the start to 2008-03-28, which is not the configured 2008-01-01.
