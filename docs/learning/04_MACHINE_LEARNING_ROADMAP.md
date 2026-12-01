# 04 — MACHINE LEARNING ROADMAP

Topic → concept file → repository file → exercise. Read a topic only when you have a question the
code raises; otherwise you will memorise and retain nothing.

---

## 0. Orienting table

| Topic | Concept | Code | Do you need to implement it? |
|---|---|---|---|
| Bias–variance | [07](../concepts/07_MACHINE_LEARNING.md) §1 | — | understand only |
| Ridge / Lasso / ElasticNet | §2–3 | `models/ml_models.py::LinearVolatilityModel` | yes, in NumPy |
| Trees & bagging | §4 | `::TreeVolatilityModel` (`random_forest`) | understand |
| Gradient boosting | §5 | `::TreeVolatilityModel` (`lightgbm`) | understand, then tune |
| Feature importance | §6 | `reports/figures/feature_importance.png` | compute yourself |
| Cross-validation vs frozen split | §7 | `features/builder.py::partition_splits` | understand deeply |
| RNN / LSTM | [08](../concepts/08_DEEP_LEARNING.md) §4 | `models/deep_models.py::LSTMVolatilityNet` | yes, gate equations |
| Attention / Transformers | [09](../concepts/09_TRANSFORMERS_AND_ATTENTION.md) | `PatchTSTVolatilityNet`, `iTransformerVolatilityNet` | yes, one head by hand |
| Conformal prediction | [15](../concepts/15_CONFORMAL_PREDICTION.md) | `uncertainty/conformal.py` | yes, 10 lines |

---

## 1. The one idea that governs everything here

**The sample is small and the signal is weak.** 2 869 training rows, 65 features, one target with
a signal-to-noise ratio near 0.2. Consequences:

- Regularisation is not optional (Ridge beats OLS-with-all-features in stability).
- Trees win because they can ignore useless features; a linear model cannot.
- Transformers lose because they have tens of thousands of parameters and ~1 M input scalars
  (`2869 × 30 × 12`). Kernel-launch overhead exceeds arithmetic on the GPU too, which is why the
  LSTM ran **0.91×** — *slower* — on the RTX 5060.
- Every extra degree of freedom costs you more than it buys.

Internalise this before reading a single paper about deep forecasting.

---

## 2. Regularisation, in order

| Step | What to do | What you should see |
|---|---|---|
| 1 | Fit OLS on all 65 features | unstable coefficients, worse validation QLIKE than HAR |
| 2 | Fit Ridge, sweep $\alpha\in\{0.01,0.1,1,10,100\}$ | a U-shape in validation QLIKE; the minimum near 1–10 |
| 3 | Fit Lasso at the same grid | sparse solution, exact zeros |
| 4 | Fit ElasticNet | between the two |
| 5 | Compare to HAR | HAR has 3 parameters and is competitive — the honest conclusion |

Code: `LinearVolatilityModel(kind=..., alpha=...)`. Note the repo hardcodes `alpha=1.0` for Ridge
and never searches (F12); step 2 is *your* job.

**Exercise.** Produce the Ridge path plot (validation QLIKE vs $\alpha$ on a log axis) and explain
the right-hand rise with effective degrees of freedom. Put it in a notebook, not in the repo.

---

## 3. Trees and boosting

| Concept | The interview question | The answer in this repo |
|---|---|---|
| Why can't a tree extrapolate? | What is the prediction outside the training range of a feature? | The last leaf's mean — so 2022–2026 volatility above the 2008–2019 range is under-predicted |
| Why does boosting beat bagging here? | Bias or variance? | Boosting reduces bias with shallow trees; 200 trees at depth 4 = strong bias reduction with controlled variance |
| What does `num_leaves=15, max_depth=4` mean? | Why both? | Depth bounds interaction order; leaves bound capacity |
| What can go wrong with `n_jobs=-1`? | Why is that a bug here? | The project caps CPU at 8 threads because 16 threads was measured 40 % **slower**; RF ignores that cap |

---

## 4. Feature importance — and its traps

The repo plots importance (`reports/figures/feature_importance.png`). Three ways to compute it:

1. **Impurity/Gini** — fast, biased toward high-cardinality features.
2. **Permutation** — model-agnostic, measures the actual loss increase. Use this.
3. **SHAP** — additive attributions, per-prediction. Not in the repo (U25).

**Trap.** Correlated features split their importance. The 25 volatility features are near-collinear,
so a single `rv_20d` may look unimportant when it is fully represented by its neighbours. Always
report importances in groups, not singly.

---

## 5. Sequence models

| Model | Inductive bias | Parameter count order | When it should win |
|---|---|---|---|
| MLP on lags | none (fixed window) | ~10³ | always a strong baseline |
| LSTM | sequential state | ~10⁴ | long-range dependence, larger samples |
| PatchTST | local patches + attention | ~10⁵ | long series, channel independence |
| iTransformer | variates as tokens | ~10⁵ | many correlated variates |

The measured result: none of them beat LightGBM at this sample size, and two were significantly
worse (PatchTST p = 0.0108, iTransformer p = 0.0281). Read
[../concepts/08_DEEP_LEARNING.md](../concepts/08_DEEP_LEARNING.md) §7 before concluding anything
about Transformers in general — the conclusion is about *this sample*.

**Exercise.** Count parameters in `PatchTSTVolatilityNet` by layer. Find which layer dominates and
compute parameters-per-training-row. Anything above ~10 is a warning sign at 2 869 rows.

---

## 6. Evaluation of ML in finance (the part most courses skip)

| Rule | Why | Where it is enforced |
|---|---|---|
| Split chronologically, never randomly | random splits leak the future into the past | `partition_splits` |
| Fit preprocessing on train only | scaler means are information | `RobustTrainScaler` |
| Select on validation, report on test once | otherwise the test set becomes a validation set | R5 |
| Use a proxy-robust loss | MSE rewards fitting noise in the proxy | `compute_qlike` |
| Correct for multiple comparisons | 12 models × pairwise tests will produce false positives | ❌ not done (F9) |
| Report interval estimates | a QLIKE difference of 0.02 with no CI is not a result | ❌ not done (F9) |

---

## 7. A 6-week study plan

| Week | Read | Implement | Checkpoint |
|---|---|---|---|
| 1 | bias–variance, Ridge | Ridge from scratch + gradient check | reproduce `alpha=1.0` QLIKE within 1e-6 |
| 2 | Lasso/ElasticNet, KKT | coordinate descent for Lasso | sparsity pattern matches sklearn |
| 3 | trees, bagging, boosting | a depth-2 stump ensemble by hand | beat a constant predictor on validation |
| 4 | metrics, DM test | DM test from scratch | match `diebold_mariano_test` on stored predictions |
| 5 | conformal | split conformal, 10 lines | coverage within 2 pp of nominal on a synthetic iid set |
| 6 | attention | single-head attention by hand | match `nn.MultiheadAttention` for one head |

## 8. Anti-patterns to unlearn

- "Accuracy" as a metric for a continuous conditional variance.
- Random `train_test_split` on time series.
- Tuning on the test set "just once".
- Reporting the best of 20 configurations without the other 19.
- Assuming a bigger model is a better model at 2 869 rows.
- Reading a non-significant p-value as support for your hypothesis (this is exactly audit F8).

## Next

[05_PYTHON_AND_PYTORCH_ROADMAP.md](05_PYTHON_AND_PYTORCH_ROADMAP.md) — the tooling drills.
