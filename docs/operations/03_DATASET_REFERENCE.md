# 03 — DATASET REFERENCE

Every data artefact in the repository, its real shape, date range and provenance. Inspected
directly on 2026-11-04; nothing here is copied from a plan.

---

## 1. Lineage

```
Yahoo Finance ──► data/raw/*.parquet ──► align_and_clean ──► data/interim/aligned_daily.parquet
                                                                      │
                            ┌─────────────────────────────────────────┴──────────────┐
                            ▼                                                        ▼
              build_raw_features (65 cols)                        compute_target_dataset (6 cols)
                            │                                                        │
                            └──────────────► partition_splits + RobustTrainScaler ◄──┘
                                                        │
                            data/processed/{train,validation,test}_{features_raw,
                                            features_scaled,targets}.parquet
```

Rule **R4** lives here: every column in `*_features_*.parquet` is known by 15:30 IST of the
origin date, and provenance is recorded per feature in `feature_metadata.json`.

---

## 2. `data/raw/` — immutable downloads

| File | Ticker | Rows | Role |
|---|---|---|---|
| `NSEI_2008-01-01_2026-11-01.parquet` | `^NSEI` | 4 619 | target index (NIFTY 50) |
| `NSEBANK_2008-01-01_2026-11-01.parquet` | `^NSEBANK` | 4 634 | domestic risk-appetite covariate |
| `INDIAVIX_2008-01-01_2026-11-01.parquet` | `^INDIAVIX` | 4 572 | implied-volatility covariate |

Columns per file (5): `open`, `high`, `low`, `close`, `volume`. Indices report `volume = 0`
throughout — that is why `configs/data.yaml` sets `zero_volume_allowed: true`.

### `data/raw/manifest.json` (integrity record)

| File | SHA-256 | Retrieved (UTC) |
|---|---|---|
| NSEI | `8b651fb1dc05dc32e2e06b5f0df302895b9b709c6829ae0c109a818a11d8568a` | 2026-11-02T15:17:06 |
| NSEBANK | `338e364ac4f289bf094b128aebf6f1a2ecbcceb18fd0ddeb5284064de91e3fe5` | 2026-11-02T15:17:06 |
| INDIAVIX | `f5a7b0475c7310e14496d3046c2b50e189c088fdc61d1a8964e7eb609543d318` | 2026-11-02T15:17:07 |

Re-downloading will change these hashes (Yahoo revises history and appends sessions). Any
number in `reports/tables/` is tied to the hashes above.

Row-count differences (4 619 / 4 634 / 4 572) are the reason alignment exists: an index can have
a session the VIX does not, and vice versa.

---

## 3. `data/interim/aligned_daily.parquet`

**Shape 4 619 × 23.** The NIFTY 50 calendar is authoritative; covariates are reindexed onto it.

| Column | Type | Missing policy |
|---|---|---|
| `target_open/high/low/close/volume` | level | never missing (defines the calendar) |
| `banknifty_open/high/low/close` | level | forward-filled ≤ 3 days, `*_is_stale` flag set |
| `banknifty_volume` | level | reindexed, **not** filled, never used downstream |
| `indiavix_open/high/low/close` | level | forward-filled ≤ 3 days, `*_is_stale` flag |
| `indiavix_volume` | level | reindexed, not filled, never used |

Nine `*_is_stale` boolean columns exist (4 Bank NIFTY levels + 4 VIX levels + the volumes are not
flagged). Returns are never filled — a stale covariate produces a **return of 0** for that day,
which is the intended conservative behaviour.

---

## 4. `data/processed/` — the modelling matrix

| File | Rows | Cols | Contents |
|---|---|---|---|
| `train_features_raw.parquet` | 2 869 | 65 | unscaled features, 2008-03-28 → 2019-12-31 |
| `train_features_scaled.parquet` | 2 869 | 65 | RobustScaler fit on **train only** |
| `train_targets.parquet` | 2 869 | 6 | see §5 |
| `validation_features_raw.parquet` | 498 | 65 | 2020-01-01 → 2021-12-31 |
| `validation_features_scaled.parquet` | 498 | 65 | scaled with **train** parameters |
| `validation_targets.parquet` | 498 | 6 | |
| `test_features_raw.parquet` | 1 187 | 65 | 2022-01-03 → 2026-10-23 |
| `test_features_scaled.parquet` | 1 187 | 65 | scaled with **train** parameters |
| `test_targets.parquet` | 1 187 | 6 | |
| `feature_metadata.json` | 65 entries | — | `name`, `group`, `available_at`, `description` |

### Feature groups (65 total)

| Group | Count | Examples |
|---|---|---|
| `returns` | 25 | `ret_lag0/1/2/3/5/10/21`, `ret_sq_lag{k}`, `ret_abs_lag{k}`, `ret_sign_lag{k}`, cumulative returns |
| `volatility` | 25 | rolling vol (5/10/20/30/60), rolling RV, EWMA (10/20/60), downside semivariance, vol-of-vol, drawdown, Parkinson |
| `cross_asset` | 15 | Bank NIFTY returns/lags, NIFTY↔Bank correlation (20/60), covariance, beta; VIX level/diff/VRP/ratio |

Every entry carries `available_at: "t_close_1530_IST"`. That field is the machine-readable form of
R4 and the thing to check before adding a feature.

**Subset sizes used in the H1 ablation:** NIFTY-only 44 (reported as 50 columns including
warm-up artefacts), NIFTY+Bank 52, full 65.

---

## 5. Targets (`*_targets.parquet`, 6 columns)

Base quantity, computed on the aligned series with $r_t = \ln(P_t/P_{t-1})$:

$$
RV_{t,t+5} = \sum_{i=1}^{5} r_{t+i}^{2}
$$

| Column | Definition | Used by |
|---|---|---|
| `target_rv_5d` | $RV_{t,t+5}$ | HAR in variance mode, GARCH family, VaR (§7) |
| `target_rvol_5d` | $\sqrt{RV_{t,t+5}}$ | reported volatility MAE/RMSE |
| `target_log_rvol_5d` | $\ln\sqrt{RV_{t,t+5}}$ | **every ML and DL model** |
| `target_annualized_rvol_5d` | $\sqrt{RV}\cdot\sqrt{252/5}$ | percentage-scale reporting |
| `target_parkinson_5d` | 5-day sum of Parkinson range variance | robustness proxy |
| `target_garman_klass_5d` | 5-day sum of Garman–Klass variance | robustness proxy |

The last 5 rows of each split's target file are NaN by construction (no future returns). Because
targets are computed on the **full** series before slicing, the 5 boundary rows of train and
validation carry labels made of the *next* split's returns — audit finding **F2**, a real
(albeit 5-row) crossing of the R5 lock.

---

## 6. `runs/` — saved predictions (the R6 evidence base)

| File | Shape | Columns |
|---|---|---|
| `baselines_validation_preds.parquet` | 498 × 5 | HAR-RV (Variance), Log-HAR (Smearing), GARCH(1,1)-t, EGARCH(1,1)-t, `true_rv_5d` |
| `ml_validation_preds.parquet` | 498 × 7 | HAR-RV [Baseline], Ridge, Lasso, ElasticNet, Random Forest, LightGBM, `true_rv_5d` |
| `deep_validation_preds.parquet` | 498 × 6 | HAR-RV [Baseline], LightGBM [Benchmark], LSTM, PatchTST, iTransformer, `true_rv_5d` |

These three files are what `run_regime_experiments.py` reads and what
`run_uncertainty_experiments.py` uses as calibration data. If they are missing, both phases fail.
There is **no test-period prediction file** — Phase 7 recomputes test predictions in-process.

---

## 7. `reports/` — derived artefacts

| Path | Produced by | Contents |
|---|---|---|
| `tables/data_quality.md` | `validate_data.py` | 8 validation checks per instrument |
| `tables/phase3_baseline_results.md` | `run_baselines.py` | 4 econometric models, validation |
| `tables/phase4_ml_results.md` | `run_ml_experiments.py` | 5 ML models + HAR |
| `tables/phase4_h1_ablation.md` | `run_ml_experiments.py` | 3 feature subsets |
| `tables/phase5_deep_results.md` | `run_deep_experiments.py` | 3 sequence models + 2 baselines |
| `tables/phase6_regime_results.md` | `run_regime_experiments.py` | 12 models × 3 regimes |
| `tables/phase7_conformal_coverage.md` | `run_uncertainty_experiments.py` | coverage at 90/95/99 % |
| `tables/phase7_risk_backtest.md` | `run_uncertainty_experiments.py` | Kupiec/Christoffersen |
| `figures/*.png` | EDA, phase scripts | 13 figures |
| `optimization/*` | benchmark scripts | hardware and ONNX benchmarks |

`reports/FINAL_REPORT.md` is hand-written synthesis; it is the only report not regenerated by a
script, and it contains the H4 claim that does not match pre-registration (F3).

---

## 8. Integrity checks you can run

```bash
# hashes match the manifest?
.venv/Scripts/python.exe -c "
import hashlib,json,pathlib
m=json.load(open('data/raw/manifest.json'))
for k,v in m.items():
    print(k, hashlib.sha256(pathlib.Path('data/raw',k).read_bytes()).hexdigest()==v['sha256'])"

# splits disjoint and ordered?
.venv/Scripts/python.exe -c "
import pandas as pd
d={s:pd.read_parquet(f'data/processed/{s}_features_raw.parquet').index for s in ['train','validation','test']}
print({s:(str(i.min().date()),str(i.max().date()),len(i)) for s,i in d.items()})
print('overlap', len(d['train'].intersection(d['validation'])), len(d['validation'].intersection(d['test'])))"

# 65 features, 6 targets?
.venv/Scripts/python.exe -c "
import pandas as pd
print(pd.read_parquet('data/processed/train_features_raw.parquet').shape,
      pd.read_parquet('data/processed/train_targets.parquet').shape)"
```
