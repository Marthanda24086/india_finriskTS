# 03 — FEATURE ENGINEERING

> **Status: ✅ Implemented and verified.** 65 features in three groups, built by
> `FeatureBuilder.build_raw_features` (`src/indiafints/features/builder.py`) from
> `build_return_features`, `build_volatility_features`, `build_cross_asset_features`.

---

## 1. The count, proven

| Group | Function | Count | Breakdown |
|---|---|---|---|
| Returns | `build_return_features` | **25** | 4 at lag 0 (`ret_lag0`, `ret_sq_lag0`, `ret_abs_lag0`, `ret_sign_lag0`) + 6 lags × 3 (`ret_lagk`, `ret_sq_lagk`, `ret_abs_lagk`) + 3 cumulative |
| Volatility | `build_volatility_features` | **25** | 5 windows × 3 (`vol_roll_std_wd`, `vol_roll_ann_wd`, `vol_past_rv_wd`) + 3 EWMA + 2 downside semivar + 1 vol-of-vol + 2 drawdown + 2 Parkinson |
| Cross-asset | `build_cross_asset_features` | **15** | 3 Bank NIFTY returns + 2 windows × 3 (corr, cov, beta) + 6 VIX |
| **Total** | | **65** | matches `train_features_raw.parquet` |

---

## 2. Return features — `features/returns.py`

| Feature | Formula | Note |
|---|---|---|
`ret_lag0` | $r_t$ | today's return, known at 15:30 |
`ret_sq_lag0` | $r_t^2$ | the instantaneous variance proxy |
`ret_abs_lag0` | $\lvert r_t\rvert$ | robust to a single outlier; closer to Gaussian |
`ret_sign_lag0` | $\operatorname{sign}(r_t)$ | separates leverage (down) from rally (up) |
`ret_lag{k}` | $r_{t-k}$, $k\in\{1,2,3,5,10,21\}$ | short-memory information |
`ret_sq_lag{k}` | $r_{t-k}^2$ | ARCH-style memory |
`ret_abs_lag{k}` | $\lvert r_{t-k}\rvert$ | |
`ret_cum_{W}d` | $\sum_{i=0}^{W-1}r_{t-i}$, $W\in\{5,10,21\}$ | momentum / trend |

**Leakage audit:** every term uses `shift(k)` with $k\ge0$ or a backward `rolling`. No `shift(-1)`.
`tests/test_no_leakage.py::test_leakage_1` proves it by perturbing a future value and confirming no
feature changes.

**Interpretation trap:** `ret_sign_lag0` is a *discrete* feature (−1/0/1). Trees split on it fine;
a linear model treats it as an ordered number, which is wrong in principle but harmless in practice
because the sign's information is mostly in `ret_lag0`'s magnitude anyway.

---

## 3. Volatility features — `features/volatility.py`

| Feature | Formula | Interpretation |
|---|---|---|
`vol_roll_std_{W}d` | $\operatorname{sd}(r_{t-W+1..t})$ | the classic historical volatility |
`vol_roll_ann_{W}d` | above $\times\sqrt{252}$ | same information, different units — **redundant** with the row above |
`vol_past_rv_{W}d` | $\sum_{i=0}^{W-1}r_{t-i}^2$ | Corsi's RV component (a sum, not a mean) |
`vol_ewma_{S}d` | $\sqrt{\operatorname{EWMA}_{S}(r^2)}$ | exponential weighting, comparable to RiskMetrics |
`vol_downside_semivar_{W}d` | $\operatorname{mean}\big(r^2\mathbb 1\{r<0\}\big)$ | leverage-effect proxy |
`vol_vol_of_vol_20d` | $\operatorname{sd}(\text{vol\_roll\_std\_20d})$ over 20 days | volatility instability |
`vol_drawdown_{W}d` | $(P_t-\max_{W}P)/\max_{W}P$ | stress state, always ≤ 0 |
`vol_parkinson_{W}d` | $\sqrt{252\cdot\operatorname{mean}\big(\tfrac{\ln(H/L)^2}{4\ln2}\big)}$ | range-based, ~5× more efficient than close-to-close |

Windows: `[5, 10, 20, 30, 60]`; EWMA spans `[10, 20, 60]`; configurable via `configs/features.yaml`.

### 3.1 The collinearity you should know about

`vol_roll_std_5d`, `vol_roll_ann_5d` and `vol_past_rv_5d` (scaled) are near-monotone transforms of
one another. Across the 15 rolling features the effective rank is far below 15. Consequences:

- Ridge is well-behaved; OLS would be unstable.
- Lasso picks one of each triple arbitrarily.
- Split-gain importance is spread arbitrarily across the triple.

This is why the audit notes the Ridge-vs-Lasso QLIKE difference (−6.188 vs −6.284) is a
regularisation artefact rather than a modelling insight.

### 3.2 Parkinson needs High/Low

`if high is not None and low is not None` — otherwise those two columns vanish and the feature count
drops to 63 without an error. Same silent-skip hazard as the cross-asset block.

---

## 4. Cross-asset features — `features/cross_asset.py`

| Feature | Formula | Economic content |
|---|---|---|
`cross_bank_ret_lag0` | $\ln(B_t/B_{t-1})$ | Bank NIFTY leads broad risk appetite |
`cross_bank_ret_lag1` | lagged | |
`cross_relative_ret_bank` | $r^{\text{bank}}_t-r^{\text{nifty}}_t$ | sector rotation signal |
`cross_bank_corr_{W}d` | $\operatorname{corr}_W(r^{\text{nifty}},r^{\text{bank}})$, $W\in\{20,60\}$ | co-movement; rises in crises |
`cross_bank_cov_{W}d` | $\operatorname{cov}_W$ | |
`cross_bank_beta_{W}d` | $\operatorname{cov}_W/\operatorname{var}_W(r^{\text{nifty}})$ | bank sensitivity to the index |
`cross_vix_level` | $VIX_t$ | implied 30-day vol — the strongest single predictor |
`cross_vix_diff_1d` | $\Delta VIX$ | fear spike detector |
`cross_vix_diff_5d` | 5-day change | sustained repricing |
`cross_vix_log_diff_1d` | $\ln(VIX_t/VIX_{t-1})$ | scale-free version of the 1-day diff |
`cross_vrp_spread_20d` | $VIX_t - 100\sqrt{252}\,\hat\sigma^{20d}_t$ | variance risk premium: implied minus realised |
`cross_vix_rv_ratio_20d` | $VIX/(100\sqrt{252}\hat\sigma^{20d})$ | premium as a ratio, more stationary |

### 4.1 Why VRP is the most interesting feature

$VIX - RV$ is the price of variance insurance. It is positive on average (investors pay up for
protection), spikes when realised vol overshoots implied, and mean-reverts. In this project
`cross_vrp_spread_20d` and `cross_vix_level` dominate split-gain importance — which is the
mechanistic reason H1 (cross-asset information) succeeded: it is not the *bank* features doing the
work, it is the implied-volatility block.

### 4.2 The same-session assumption

Both Bank NIFTY and India VIX close at 15:30 IST, so contemporaneous values are legal under R4. India
VIX is *published* marginally after the equity close; a strict implementation would `.shift(1)`. See
[01_DATA_PIPELINE.md](01_DATA_PIPELINE.md) §5 and exercise 3 there.

---

## 5. Scaling — `RobustTrainScaler`

```python
median = X_train.median()          # per column
iqr    = X_train.quantile(.75) - X_train.quantile(.25)
z      = (X - median) / iqr.replace(0, 1.0)
```

Fitted on **train only**; applied unchanged to validation and test. Two design choices worth
defending:

- **Median/IQR, not mean/std.** Returns and squared returns have kurtosis in the tens; a mean/std
  scaler would be dominated by March 2020, compressing 95 % of the training data toward zero.
- **Zero-IQR guard.** A constant column would divide by zero. Replacing with 1.0 leaves the column
  at 0 after centring — harmless, and it keeps the column count stable.

`tests/test_no_leakage.py::test_leakage_3` verifies that extreme test values cannot change the fitted
parameters. Every ML model consumes `X_scaled`; HAR and GARCH consume raw returns directly.

---

## 6. Metadata and availability

`FeatureMetadata(feature_name, feature_group, available_at="t_close_1530_IST", description)` is
recorded for all 65 features and dumped to `data/processed/feature_metadata.json`. This is a genuinely
good practice: it makes R4 auditable rather than asserted.

**But:** `available_at` is a single constant string for every feature, so the JSON cannot distinguish
a same-session VIX value from a lagged return. To make it meaningful, use
`"t_close_1530_IST"` vs `"t-1_close"` etc.

---

## 7. Audit findings attached to this module

| ID | Finding | Consequence |
|---|---|---|
| — | Cross-asset block silently skipped if a covariate is missing | feature count changes without error |
| — | `vol_roll_ann_*` duplicates `vol_roll_std_*` | 5 redundant columns of 65 |
| — | `available_at` is constant | metadata cannot prove per-feature timing |
| — | `configs/features.yaml` `transformations.winsorize: false` | the option is not implemented at all |
| — | `*_is_stale` flags never used as features | available signal discarded |

None of these invalidates the reported results. All are documented in
[../operations/08_UPGRADING_THE_PROJECT.md](../operations/08_UPGRADING_THE_PROJECT.md).

---

## 8. Where to add a new feature

1. Create the column inside the right `build_*_features` function, using only `shift(≥0)`, `rolling`
   or `ewm`. Never index forward.
2. Register it in `FeatureBuilder.build_raw_features` (the metadata loop already iterates
   `df.columns`, so a new column is picked up automatically — but the group assignment is per-block).
3. Rerun `make features` (or `python scripts/build_features.py`).
4. Add an assertion that the total count is now 66.
5. Add a leakage test: perturb $r_{t+1}$ and assert the new column at $t$ is unchanged.
6. Rerun `run_ml_experiments.py` and report the validation QLIKE delta with a DM test. **Do not**
   select on test.

---

## 9. Exercises

1. **Count them.** Load `train_features_raw.parquet`, `print(df.shape)`, and reconcile 65 against
   the three groups. Where are the 60-day warm-up NaNs?
2. **Rank.** Compute the SVD of the scaled train matrix and plot the singular-value spectrum. How
   many components carry 99 % of the variance?
3. **Remove the duplicates.** Drop the `vol_roll_ann_*` columns (60 features), refit Ridge, and
   compare QLIKE. Did the redundancy cost anything?
4. **Stale VIX as a feature.** Add `vix_is_stale` (from the aligned panel) and rerun. Does the model
   use it in turbulent periods?
5. **VRP only.** Build a 1-feature model on `cross_vrp_spread_20d` alone and compare QLIKE against
   HAR-RV. This is the sharpest possible test of "where does H1's gain come from".

---

## 10. Next

[04_TARGET_CONSTRUCTION.md](04_TARGET_CONSTRUCTION.md) — the target, and why the last five rows of
every split are the dangerous ones.
