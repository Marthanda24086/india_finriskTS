# 02 — CONFIGURATION REFERENCE

All five YAML files in `configs/`, key by key, with **what the code actually does with each key**.
Verified by reading every consumer on 2026-11-04.

The most important fact in this document: **two of these files are only partly alive.**
`configs/models.yaml` and `configs/experiments.yaml` contain keys and whole experiment
definitions that no script reads (audit F12). They are documentation, not configuration.

---

## 1. `configs/data.yaml`

Consumed by `scripts/download_data.py`, which passes it to `YahooProvider` and `DataValidator`.

| Key | Value | Effect |
|---|---|---|
| `instruments.target.name` | `NIFTY 50` | label only; used in report headings |
| `instruments.target.yahoo_ticker` | `^NSEI` | **the only key that decides what is downloaded** |
| `instruments.covariates[].yahoo_ticker` | `^NSEBANK`, `^INDIAVIX` | downloaded as covariates |
| `date_range.start` / `.end` | `2008-01-01` / `2026-11-01` | passed to `yf.download`; the filename embeds both dates |
| `provider.primary` | `yahoo` | selects `YahooProvider` |
| `provider.fallback` | `csv` | ❌ **never used** — no code path falls back (F12) |
| `provider.raw_dir` | `data/raw` | output directory |
| `validation.max_stale_days` | `3` | tolerance for consecutive identical closes |
| `validation.extreme_return_threshold` | `0.15` | flags any daily return beyond ±15 % |
| `validation.calendar_gap_days` | `5` | flags a gap in the trading calendar longer than this |
| `validation.zero_volume_allowed` | `true` | suppresses the zero-volume failure (indices report 0 volume on Yahoo) |
| `missing_data_policy.returns` | `no_fill` | returns are never forward-filled — enforced in `align_and_clean` |
| `missing_data_policy.levels_max_ffill_days` | `3` | max forward-fill for level columns, with `*_is_stale` flag |
| `missing_data_policy.backfill` | `false` | never backfill |

`zero_volume_allowed: true` is not cosmetic: index tickers (`^NSEI`) return volume 0 for every
row, so without it every validation run fails on the volume check.

---

## 2. `configs/features.yaml`

Read by `scripts/build_features.py` → `FeatureBuilder`.

| Key | Value | Effect |
|---|---|---|
| `forecast_origin.time_ist` | `15:30` | documentation of the cutoff; not enforced in code |
| `forecast_origin.calendar` | `NSE` | documentation only; the target index *is* the calendar |
| `target.horizon_days` | `5` | **live** — sets the target horizon in `compute_target_dataset` |
| `target.scale` | `log_rvol` | live — which target the ML/DL models regress on |
| `target.proxy` | `close_to_close` | documentation; the RV proxy is fixed by the return series |
| `target.robustness_proxy` | `parkinson` | selects which alternative proxy is emitted as an extra target column |
| `feature_groups.returns.lags` | `[1,2,3,5,10,21]` | live — one `ret_lag{k}` + squares/abs/signs per lag |
| `feature_groups.returns.cumulative_windows` | `[5,10,21]` | live — cumulative return over each window |
| `feature_groups.volatility.rolling_windows` | `[5,10,20,30,60]` | live — rolling vol and RV per window |
| `feature_groups.volatility.ewma_spans` | `[10,20,60]` | live — `ewm(span=s)` volatility |
| `feature_groups.volatility.downside_semivariance_windows` | `[20,60]` | live — semivariance on negative returns only |
| `feature_groups.cross_asset.rolling_correlation_windows` | `[20,60]` | live — NIFTY↔Bank NIFTY correlation |
| `feature_groups.cross_asset.vix_spreads` | `true` | live — VRP (VIX − realised) and VIX/realised ratio |
| `feature_groups.*.enabled` | `true` | live — set a group to `false` to shrink the matrix |
| `feature_groups.*.available_at` | `t_close` | written into `feature_metadata.json` as `t_close_1530_IST` |
| `transformations.winsorize` | `false` | ❌ **not implemented at all** — flipping this does nothing (F12) |
| `transformations.scaler` | `robust` | only `robust` exists; `RobustTrainScaler` is the only scaler class |

**Column-count consequence.** Setting `cross_asset.enabled: false`, or downloading without
`^NSEBANK`/`^INDIAVIX`, silently changes 65 features to ~44–52. Nothing asserts the count
(audit finding, §1 "Feature engineering"). Every downstream model reads the matrix it is given,
so a silent shrinkage would still run and still produce plausible numbers.

---

## 3. `configs/split.yaml`

Read by `partition_splits`. This is the **R5 test lock** in file form.

| Key | Value | Effect |
|---|---|---|
| `train.start_date` / `.end_date` | `2008-01-01` / `2019-12-31` | inclusive slice bounds |
| `validation.start_date` / `.end_date` | `2020-01-01` / `2021-12-31` | inclusive |
| `test.start_date` / `.end_date` | `2022-01-01` / `2026-11-01` | inclusive, frozen |
| `*.description` | free text | documentation only |

Realised boundaries after `dropna` on the joined frame:

| Split | Rows | First date | Last date |
|---|---|---|---|
| train | 2 869 | 2008-03-28 | 2019-12-31 |
| validation | 498 | 2020-01-01 | 2021-12-31 |
| test | 1 187 | 2022-01-03 | 2026-10-23 |

The train start is later than `start_date` because the first 21 rows have no 21-day volatility
history; the test end is earlier than `end_date` because the 5-day target needs 5 future rows.

**Editing this file invalidates every reported number.** There is no validation that the three
windows are disjoint or ordered — a typo produces overlapping splits silently.

---

## 4. `configs/models.yaml`

| Key | Value | Consumed? | Detail |
|---|---|---|---|
| `baselines.har_rv.lags` | `[1,5,22]` | ❌ | `HarRvModel` hardcodes day/week/month windows in `_extract_har_features` (F12) |
| `baselines.garch.p/Q` | `1/1` | ❌ | the script constructs `GARCH(1,1)` literally |
| `baselines.garch.dist` | `skewt` | ❌ | `GarchBaselineModel` uses `StudentsT`; `skewt` is never selected |
| `baselines.egarch.*` | `1/1/skewt` | ❌ | same |
| `ml_models.ridge.alphas` | 5 values | ❌ | no search loop exists; the reported Ridge is `alpha=1.0` hardcoded |
| `ml_models.lightgbm.n_estimators` | `200` | ⚠️ duplicated | the value in code happens to match; changing the YAML has no effect |
| `ml_models.lightgbm.learning_rate` | `0.03` | ⚠️ duplicated | ditto |
| `ml_models.lightgbm.max_depth` | `4` | ⚠️ duplicated | ditto |
| `ml_models.lightgbm.num_leaves` | `15` | ⚠️ duplicated | ditto |
| `ml_models.lightgbm.subsample` | `0.8` | ⚠️ duplicated | ditto |
| `ml_models.lightgbm.colsample_bytree` | `0.8` | ⚠️ duplicated | ditto |
| `ml_models.lightgbm.random_state` | `42` | ⚠️ duplicated | ditto |

Treat this file as **the place hyper-parameters would live once a search exists**. Until then, the
authoritative values are the literals in `run_ml_experiments.py` and `models/har.py`.

---

## 5. `configs/experiments.yaml`

**No script opens this file.** It records the intended design of three experiments
(`exp01_univariate_vs_multivariate`, `exp02_ml_vs_econometrics`, `exp03_regime_evaluation`) with
hypothesis links. All three were performed by dedicated scripts whose model lists do not
necessarily match the lists here.

| Key | Intended meaning | Reality |
|---|---|---|
| `reproducibility.seed` | `42` | matches `DeepVolatilityModel(seed=42)` and `random_state=42` in benchmarks; not read from YAML |
| `reproducibility.track_git_hash` | `true` | `get_git_commit_hash()` exists in the package but is never called by a run script |
| `reproducibility.track_env_specs` | `true` | `get_environment_info()` exists, never called |
| `experiments[].id` | experiment identifier | decorative — no run ID appears in `runs/` |
| `experiments[].models` | intended model list | e.g. `exp02` omits RandomForest and LSTM, which were in fact run |
| `experiments[].feature_sets` | `nifty_only` … `full_multivariate` | the ablation exists in `run_ml_experiments.py` with different labels |

Migrating to real experiment tracking is
[08_UPGRADING_THE_PROJECT.md](08_UPGRADING_THE_PROJECT.md) item U6.

---

## 6. Where the real settings live

| Setting | True location |
|---|---|
| Split boundaries | `configs/split.yaml` ✅ |
| Feature groups and windows | `configs/features.yaml` ✅ |
| HAR windows | `models/har.py::_extract_har_features` |
| GARCH family and distribution | `models/garch.py` (`StudentsT` literals) |
| Ridge/Lasso/ElasticNet alphas | `scripts/run_ml_experiments.py` |
| LightGBM/RF hyper-parameters | `scripts/run_ml_experiments.py`, `run_uncertainty_experiments.py` |
| Deep model lookback / epochs / width | `models/deep_models.py` defaults |
| Conformal window (252) and α grid | `scripts/run_uncertainty_experiments.py`, `predict_live.py` |
| Regime quantiles | `regimes/detector.py`; **hardcoded 15.90 / 21.03** in `predict_live.py` |
| CPU thread cap | `hardware/hardware_detector.py::ExecutionPolicy` (`max_cpu_threads = 8`) |
