# 07 — MACHINE LEARNING MODELS

> **Status: ✅ Implemented and verified.** `LinearVolatilityModel` (ridge/lasso/elasticnet) and
> `TreeVolatilityModel` (lightgbm/random_forest) in `src/indiafints/models/ml_models.py`; driven by
> `scripts/run_ml_experiments.py`.

---

## 1. Results (validation, 2020–2021, 498 days)

| Model | QLIKE | MSE (×1e−6) | Vol MAE (% ann) | Vol RMSE | DM vs HAR | p |
|---|---|---|---|---|---|---|
| HAR-RV (baseline) | −6.2139 | 8.14 | 7.85 % | 12.69 % | 0.000 | 1.0000 |
| Ridge (α=1.0) | −6.1882 | 5.82 | 6.84 % | 10.95 % | −0.335 | 0.7375 |
| Lasso (α=0.01) | −6.2843 | 13.41 | 6.43 % | 11.58 % | +1.535 | 0.1249 |
| ElasticNet (α=0.01) | −6.2721 | 10.01 | 6.18 % | 10.87 % | +1.058 | 0.2899 |
| **Random Forest (200)** | **−6.3134** | **4.83** | **5.97 %** | **10.17 %** | **+3.085** | **0.0020** |
| LightGBM (65 feats) | −6.2932 | 6.94 | 5.95 % | 10.91 % | +2.313 | 0.0207 |

**H1 ablation** (LightGBM, same protocol):

| Feature set | n | QLIKE |
|---|---|---|
| NIFTY only | 44 | −6.2251 |
| NIFTY + Bank | 52 | −6.2345 |
| Full multivariate | 65 | **−6.2932** |

DM(NIFTY-only vs full) = **+2.646, p = 0.0082** → H1 confirmed.

Three observations the raw table does not state:

1. **MSE and QLIKE disagree.** Ridge has the best MSE (5.82) among the linear models but a worse
   QLIKE than Lasso. QLIKE penalises under-forecasting, so a model that is occasionally too low is
   punished more than one that is uniformly mediocre. Report both; prefer QLIKE (Patton-robust).
2. **Vol MAE clearly improves** for every ML model vs HAR (6.0–6.8 % vs 7.85 %). On the metric a
   practitioner would actually use, the ML gain is unambiguous even where QLIKE is not significant.
3. **All deep-model and tree gains are small relative to interval width** — a 0.05 QLIKE improvement
   against a 90 % interval spanning an order of magnitude (see
   [../concepts/14](../concepts/14_PROBABILISTIC_FORECASTING.md) §8). Say so; do not oversell.

---

## 2. `LinearVolatilityModel`

```python
model = LinearVolatilityModel(model_type="ridge", alpha=1.0, l1_ratio=0.5, random_state=42)
model.fit(X_train_scaled, y_train["target_log_rvol_5d"])
preds = model.predict(X_val_scaled)          # variance scale
```

| Field | Value |
|---|---|
| Target | `target_log_rvol_5d` = $\tfrac12\ln RV$ |
| Back-transform | $\exp(2\hat y)\times\text{smearing}$ |
| Smearing | $\frac1N\sum e^{2e_i}$ on **in-sample** residuals |
| sklearn objects | `Ridge(alpha)`, `Lasso(alpha, max_iter=2000)`, `ElasticNet(alpha, l1_ratio, max_iter=2000)` |
| Params exposed | `model_type, alpha, l1_ratio, smearing_factor, intercept, coefficients{}` |

**The lazy import is deliberate:**

```python
from sklearn.linear_model import ElasticNet, Lasso, Ridge   # inside __init__
```

Windows SmartAppControl blocked `sklearn.ensemble._hist_gradient_boosting._binning` on this machine at
some point. Importing at module scope makes *pytest collection* fail for the whole file. Moving the
import into `__init__` confines the failure to the models that need it. This is a machine-policy
workaround; do not "clean it up".

**`coefficients` is the interpretable output.** With 65 standardised features the coefficient signs
are economically meaningful: `cross_vix_level` positive, `vol_drawdown_20d` negative, etc. Reading
`model.get_params()["coefficients"]` sorted by absolute value is the fastest way to sanity-check that
the model learned volatility dynamics rather than noise.

---

## 3. `TreeVolatilityModel`

```python
model = TreeVolatilityModel(model_type="lightgbm", n_estimators=200, learning_rate=0.03,
                            max_depth=4, num_leaves=15, subsample=0.8,
                            colsample_bytree=0.8, random_state=42)
```

| | LightGBM | Random Forest |
|---|---|---|
| Object | `lgb.LGBMRegressor` | `RandomForestRegressor` |
| Trees | 200 | 200 |
| Depth | 4 | 4 |
| Leaves | 15 | — |
| Row sampling | `subsample=0.8` | bootstrap (default) |
| Feature sampling | `colsample_bytree=0.8` | `max_features=0.8` |
| Parallelism | LightGBM's own | `n_jobs=-1` |
| Importance | `feature_importances_` (split gain) | `feature_importances_` (impurity) |

**`max_features=0.8` for the forest is unusual** — the paper default is $\sqrt{p}\approx8$ of 65.
Using 52 of 65 features per split makes the trees highly correlated, which is exactly what bagging is
supposed to avoid. It still won, which is worth understanding: with 65 strongly collinear features,
a small `max_features` would mean each tree sees a nearly random subset of one underlying factor, and
averaging destroys the signal. So 0.8 is defensible here — but it was presumably chosen by intuition,
not search, and that should be stated.

---

## 4. The H1 ablation — `get_feature_subsets`

```python
nifty_only        = [f for f in all_features if not f.startswith("cross_")]
nifty_plus_bank   = [f for f in all_features
                     if not (f.startswith("cross_vix") or f.startswith("cross_vrp"))]
full_multivariate = list(all_features)
```

Counts: 44 / 52 / 65 (the labels in the table say "44 feats" / "52 feats" / "65 feats", and the
`n_features` column reports 50 / 59 / 65 — a genuine inconsistency in the output table: the label
counts are stale by 6 features. See §7.)

**Design flaw worth naming:** the ablation changes *two* things at once between "NIFTY only" and
"full" — it adds Bank NIFTY *and* VIX. So H1 as tested cannot separate the bank-channel effect
(−6.2345, only +0.0094 vs baseline) from the VIX-channel effect (the remaining +0.0587). The bank
block alone moves QLIKE by less than a tenth of the total gain, which strongly suggests **the VIX /
VRP block is doing all the work** — and that is a one-line follow-up: run a "NIFTY + VIX only"
subset.

---

## 5. Entry point and outputs

```
python scripts/run_ml_experiments.py
```

Writes:
- `reports/tables/phase4_ml_results.md`
- `reports/tables/phase4_h1_ablation.md`
- `reports/figures/feature_importance.png`
- `reports/figures/qlike_comparison.png` (if produced)
- `runs/*_validation_preds.parquet` (the saved prediction sets used by Phase 6/7)

---

## 6. What is missing

| Gap | Impact | Priority |
|---|---|---|
| No hyper-parameter search (`configs/models.yaml` grids unread) | 0.02–0.05 QLIKE left on the table | P2 |
| No XGBoost (named in H2) | completeness, not accuracy | P3 |
| No SHAP | cannot ask *why* in a regime | P3 |
| No "NIFTY + VIX only" subset | H1 attribution is ambiguous | **P1** (cheap) |
| No purged CV | blocks safe tuning | P1 |
| `n_jobs=-1` on RF | thread contention with BLAS pools | P2 |

---

## 7. Known inconsistencies to fix in the artefact

- `get_feature_subsets` labels are `("NIFTY Only (44 feats)", "NIFTY + Bank (52 feats)")` but the
  tables print 50 and 59. Six features were added at some point without updating the labels. **This
  is exactly what Rule R6 is about** — a hand-typed number in a table that no longer matches the run.
  Fix: build the label from `len(cols)`.
- `phase4_h1_ablation.md` mixes `n_features` from the code with a hardcoded name.

---

## 8. Exercises

1. **Coefficient reading.** Fit Ridge, sort `coefficients` by absolute value, and interpret the top
   10 economically. Are the signs what volatility theory predicts?
2. **Isolate VIX.** Add a `"NIFTY + VIX"` subset to `get_feature_subsets` and rerun. Report QLIKE and
   a DM test against "NIFTY only". This settles H1's mechanism.
3. **max_features.** Sweep RF's `max_features` ∈ {0.3, 0.5, 0.8, 1.0} with a purged CV on train. Does
   0.8 survive?
4. **Feature importance.** Plot split gain for the full model and confirm the top-10 list is dominated
   by the volatility block + `cross_vix_level`. Then compute permutation importance on validation and
   compare the orderings.
5. **Label bug.** Fix the subset labels to derive from `len(cols)`, rerun, and confirm the table is
   self-consistent.

---

## 9. Next

[08_DEEP_LEARNING_MODELS.md](08_DEEP_LEARNING_MODELS.md) — LSTM, PatchTST, iTransformer as built.
