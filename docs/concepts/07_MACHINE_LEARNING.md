# 07 — MACHINE LEARNING

The project's ML models replace "variance follows a parametric recursion" with "variance is a
learned function of 65 engineered features". This file explains what that buys, what it costs,
and what the specific estimators in `ml_models.py` actually do.

---

## 1. Supervised regression, formally

Given pairs $(x_i,y_i)_{i=1}^{n}$ with $x_i\in\mathbb R^{65}$, learn
$f:\mathbb R^{65}\to\mathbb R$ minimising expected loss on unseen data:

$$
f^\star=\arg\min_f\ \mathbb E_{(x,y)\sim P}\big[L(y,f(x))\big].
$$

You never see $P$. You see a finite sample, so you minimise the **empirical** risk
$\frac1n\sum L(y_i,f(x_i))$ and hope the gap (generalisation error) is small. Everything else in
this file is about controlling that gap.

**In this project:** $y_i=\tfrac12\ln RV_{i,i+5}$ (log-RVOL), $L$ = squared error during
training, and *reporting* is done with QLIKE on the variance scale. That mismatch is deliberate
(log training is numerically stable) but it means the training objective is not the evaluation
objective — see §8.

---

## 2. Bias–variance, and why it dominates here

$$
\mathbb E\big[(y-\hat f(x))^2\big]
=\underbrace{\sigma^2_\epsilon}_{\text{irreducible}}
+\underbrace{\big(\mathbb E[\hat f]-\mathbb E[y|x]\big)^2}_{\text{bias}^2}
+\underbrace{\mathrm{Var}(\hat f)}_{\text{variance}} .
$$

- High bias → underfitting (a linear model on a leverage effect).
- High variance → overfitting (a deep tree memorising 2 869 days).

Financial data has a **very low signal-to-noise ratio**: a good 5-day variance model has
$R^2\approx0.5$–$0.7$ on the variance scale, i.e. 30–50 % irreducible noise. So the bias–variance
trade-off is skewed toward *more* regularisation than you would use on tabular business data.
That is why `DECISIONS.md` D11 sets `max_depth=4`, `num_leaves=15`, `learning_rate=0.03`, and why
an LSTM with 2×48 hidden units is already at the edge of what 2.9 k samples can support.

---

## 3. Train / validation / test — and the three ways to get it wrong

| Split | Dates | Rows | Role |
|---|---|---|---|
| Train | 2008-03-28 → 2019-12-31 | 2 869 | fit parameters |
| Validation | 2020-01-01 → 2021-12-31 | 498 | model selection, H1/H2/H3/H5 tests |
| Test | 2022-01-03 → 2026-10-23 | 1 187 | **one** final evaluation (H6/H7) |

Three mistakes to avoid:

1. **Random shuffling** across time → future information in training. Never.
2. **Scaling before splitting** → val/test min/max leaks into the transform. The project gets
   this right: `RobustTrainScaler.fit(X_train)` only.
3. **Boundary bleed** → a training row whose *label* reaches into validation. The project gets
   this wrong by 5 rows (audit F2). Fix: embargo.

---

## 4. Regularisation

### 4.1 Ridge ($L_2$)
$$
\hat\beta=\arg\min_\beta \|y-X\beta\|^2+\alpha\|\beta\|^2
=(X^\top X+\alpha I)^{-1}X^\top y .
$$
Shrinks coefficients toward zero, never to exactly zero; handles collinearity (adds $\alpha$ to
every eigenvalue); keeps all 65 features. Effective degrees of freedom decrease
monotonically in $\alpha$.

### 4.2 Lasso ($L_1$)
$$
\hat\beta=\arg\min_\beta \|y-X\beta\|^2+\alpha\|\beta\|_1 .
$$
Produces exact zeros → feature selection. Unstable when features are highly correlated (it
picks one arbitrarily). `tests/test_ml_models.py::test_lasso_sparsity` verifies zeros appear.

### 4.3 ElasticNet
$$
\hat\beta=\arg\min_\beta \|y-X\beta\|^2+\alpha\big(\rho\|\beta\|_1+\tfrac{1-\rho}{2}\|\beta\|_2^2\big).
$$
Interpolates: $\rho=1$ is lasso, $\rho=0$ is ridge. Project default $\rho=0.5$.

### 4.4 Why $\alpha$ matters here
The feature matrix contains near-duplicates: `vol_roll_std_5d`, `vol_roll_ann_5d` and
`vol_past_rv_5d` are monotone transforms of each other. High collinearity means OLS coefficients
are unstable, ridge stabilises them, lasso picks one and discards the others. The reported
`Ridge(α=1.0)` vs `Lasso(α=0.01)` difference (QLIKE −6.188 vs −6.284) is a regularisation
effect, not a modelling insight.

**Not done:** no cross-validated $\alpha$ selection, despite `configs/models.yaml` containing a
grid (audit F12).

---

## 5. Trees

### 5.1 A single regression tree
Recursively split the feature space to minimise within-node squared error. Prediction = leaf
mean. Properties: piecewise-constant, invariant to monotone feature transforms, captures
interactions automatically, **cannot extrapolate** beyond the training range.

The extrapolation limit is not academic here: 2022–2026 volatility is *below* the 2008–2019
training range for long stretches, so a tree will predict the lowest leaf mean it has seen,
while a linear model will extrapolate downward. That is one reason Ridge beats trees in calm
regimes (Phase 6 result, `ρ` analysis).

### 5.2 Random Forest (Breiman, 2001)
Bagging + random feature subsets:
1. draw $B$ bootstrap samples;
2. grow a deep tree on each, splitting on a random subset of $m\approx\sqrt{p}$ features;
3. average predictions.

Variance reduction from averaging decorrelated trees: with correlation $\rho$ between trees,
$\mathrm{Var}(\bar f)=\rho\sigma^2+(1-\rho)\sigma^2/B$. Reducing $\rho$ (via $m$) matters more
than increasing $B$. Project config: `n_estimators=200, max_depth=4, max_features=0.8`.

### 5.3 Gradient boosting (Friedman, 2001)
Sequentially fit weak learners to the negative gradient (residual):
$$
F_m(x)=F_{m-1}(x)+\nu\,h_m(x),\qquad h_m\approx\arg\min_h\sum_i\big(r_{i,m}-h(x_i)\big)^2,
\quad r_{i,m}=-\frac{\partial L}{\partial F}(y_i,F_{m-1}(x_i)).
$$
with shrinkage $\nu$ (learning rate). **LightGBM** adds histogram binning, leaf-wise growth with
`num_leaves`, and GOSS/EFB sampling. Project config: 200 trees, lr 0.03, depth 4, 15 leaves,
subsample 0.8, colsample 0.8 — deliberately shallow.

### 5.4 XGBoost
Named in `docs/hypotheses.md` H2 ("LightGBM/XGBoost") but **not implemented** (audit F12). Adding
it is ~10 lines mirroring `TreeVolatilityModel`; it would not change the conclusion because
LightGBM and XGBoost are close cousins.

---

## 6. Feature importance — and its traps

| Method | What it measures | Trap |
|---|---|---|
| Split gain (LightGBM default) | total loss reduction from splits on a feature | biased toward high-cardinality/continuous features |
| Permutation importance | drop in validation loss when a feature is shuffled | slow; correlated features share credit arbitrarily |
| SHAP | Shapley value of a feature's contribution per prediction | expensive; **not implemented here** |

`TreeVolatilityModel.get_params()["feature_importances"]` is split-gain importance, plotted in
`reports/figures/feature_importance.png`. Interpret it as "how often the model found this
feature useful", not "this feature causes volatility". With 65 correlated features the top-15
list is dominated by the volatility block plus `cross_vix_level`, which is the expected answer.

SHAP is a genuine upgrade (Priority 3) because it can answer the *regime-conditional* question:
which features matter in turbulent periods but not calm ones.

---

## 7. Hyper-parameter tuning

The correct protocol with a frozen test set:

1. tune on training data with **time-series cross-validation** (expanding or rolling folds,
   never shuffled);
2. confirm on validation;
3. touch test once.

Time-series CV requires purging: with a 5-day target, a fold boundary must drop the last 5
training rows before the validation block, plus an embargo of 5 after. `sklearn.TimeSeriesSplit`
does **not** purge — you must do it yourself.

**Not done here:** no tuning at all. Consequence: the reported numbers are honest but not
competitive; a tuned LightGBM would likely improve by 0.02–0.05 QLIKE. Any upgrade must be
tuned on train, not validation, to preserve H1–H3's integrity.

---

## 8. The training/evaluation objective mismatch

Every ML and deep model in this project:
- **trains** on squared error in log-RVOL space,
- **evaluates** with QLIKE on the variance scale.

$$
\text{train loss}=\big(y-\hat y\big)^2,\quad y=\tfrac12\ln RV;\qquad
\text{eval loss}=\ln\hat h+\frac{RV}{\hat h},\quad \hat h=e^{2\hat y}s .
$$

Is that a problem? Partly. Squared error in log space is a reasonable surrogate, and it is
consistent with the conditional log-normality assumption. But QLIKE's asymmetry (penalising
under-forecast more) is not represented in training. Direct QLIKE training is possible —
`L(y,\hat h)` is differentiable in $\hat h$ — and would be a genuine research contribution
(Priority 3). It is currently *claimed* in the narrative (FINAL_REPORT H4 "domain loss
alignment") but not implemented (audit F16).

---

## 9. Why trees win, and why that is not a law of nature

The reported H2 result: Random Forest QLIKE −6.3134 vs HAR-RV −6.2139, DM $p=0.0020$.

Plausible mechanisms:
1. **Interactions**: volatility response to a shock depends on the *level* of VIX and the
   drawdown state — a product term a linear HAR cannot represent.
2. **Cross-asset conditioning**: `cross_vix_level` tells the tree whether a given return shock is
   "normal for this regime".
3. **Robustness**: shallow trees are insensitive to the fat tails that make a linear fit's
   residuals heteroskedastic.

Why it is not universal: trees cannot extrapolate, they need more data, and their advantage
shrinks when the feature set is close to linear (3 HAR components). A HAR-X with VIX as one
extra regressor would likely close much of the gap — a good ablation, and a hint that H1 and H2
are partly the same finding.

---

## 10. Mapping to code

| Concept | Class / call | File |
|---|---|---|
| Regularised linear | `LinearVolatilityModel(model_type="ridge"/"lasso"/"elasticnet")` | `models/ml_models.py` |
| Gradient boosting | `TreeVolatilityModel(model_type="lightgbm")` | same |
| Bagging | `TreeVolatilityModel(model_type="random_forest")` | same |
| Log-RVOL target | `target_log_rvol_5d` | `data/processed/*_targets.parquet` |
| Train-only scaling | `RobustTrainScaler` | `features/builder.py` |
| Smearing correction | `np.mean(np.exp(2*residuals))` | `ml_models.py` |
| Feature importance | `feature_importances_` | same |
| Feature ablation | `get_feature_subsets` | `scripts/run_ml_experiments.py` |

---

## 11. Exercises

1. **Ridge path.** Fit `LinearVolatilityModel(model_type="ridge")` for
   $\alpha\in\{0.01,0.1,1,10,100\}$ on train, evaluate QLIKE on validation, and plot. Where is
   the minimum, and is the curve flat enough that $\alpha=1$ was a defensible default?
2. **Collinearity.** Compute the condition number of the train feature matrix and of each
   subset. Explain the difference in Ridge's coefficient stability.
3. **Extrapolation.** Find the test-set date with the lowest `cross_vix_level`. Compare the
   Random Forest and Ridge predictions on that date with the realised value. Which is closer,
   and does that match the extrapolation story?
4. **Purged CV.** Implement a 5-fold expanding-window CV on train with a 5-row purge and 5-row
   embargo, and tune `num_leaves` ∈ {7,15,31}. Report the chosen value and the validation QLIKE.
5. **QLIKE training.** Replace `criterion = nn.MSELoss()` in `deep_models.py` with a custom
   QLIKE loss on the variance scale. Does H3 change? (Expect a small improvement; report it
   honestly either way.)

---

## 12. Next

[08_DEEP_LEARNING.md](08_DEEP_LEARNING.md) — the sequence models, and the mechanics of training
them on a GPU.
