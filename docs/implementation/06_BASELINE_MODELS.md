# 06 — BASELINE MODELS

> **Status: ✅ Implemented and verified.** `HarRvModel` (`models/har.py`),
> `GarchBaselineModel` + `GJRGarchModel` (`models/garch.py`), evaluated by
> `scripts/run_baselines.py` → `reports/tables/phase3_baseline_results.md`.

---

## 1. Results first (validation, 2020–2021, 498 days)

| Model | QLIKE | MSE (×1e−6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM vs HAR | p |
|---|---|---|---|---|---|---|
| **HAR-RV (variance)** | **−6.2139** | 8.14 | 7.85 % | 12.69 % | 0.000 | 1.0000 |
| Log-HAR (smearing) | −6.1556 | 8.66 | 7.65 % | 12.94 % | +1.106 | 0.2686 |
| GARCH(1,1)-t | −6.1953 | 8.59 | 7.96 % | 13.18 % | +0.977 | 0.3284 |
| EGARCH(1,1)-t | −6.1446 | 9.02 | 7.84 % | 13.34 % | +1.594 | 0.1110 |

**Read this table carefully — it is the most counter-intuitive result in the project.** Plain
HAR-RV in *variance* space beats the log specification and both GARCH variants, though none of the
differences is significant at 5 %. A three-regressor OLS beats a maximum-likelihood GARCH(1,1) with
Student-t innovations.

Why that is plausible:
1. HAR's three components (daily, weekly, monthly) span the same memory that GARCH's single $\beta$
   captures, but with more flexibility (`β_d, β_w, β_m` instead of one persistence parameter).
2. GARCH forecasts the *conditional variance of daily returns*; the target is a *sum of five squared
   returns*. Converting a 1-day variance recursion into a 5-day sum is exact under the model, but the
   model may be misspecified for the sum.
3. The evaluation window (COVID crash + recovery) is the hardest possible test for a model whose
   parameters were fixed on 2008–2019.

**Negative QLIKE values** are correct: $\ln h$ is very negative for small $h$, so the mean is around
−6. Compare *differences*, never the absolute level, and never across different samples.

---

## 2. HAR-RV — `HarRvModel`

### 2.1 Specification

Corsi (2009) in **variance** mode:
$$
RV_{t,t+5}=\beta_0+\beta_d\,rv^{(d)}_t+\beta_w\,rv^{(w)}_t+\beta_m\,rv^{(m)}_t+u_t,
$$
with
$$
rv^{(d)}_t=r_t^2,\quad rv^{(w)}_t=\frac15\sum_{i=0}^{4}r_{t-i}^2,\quad
rv^{(m)}_t=\frac1{22}\sum_{i=0}^{21}r_{t-i}^2 .
$$
Log mode replaces each predictor with its log and models $\ln RVOL$.

### 2.2 How the code builds the components

```python
rv_d = returns**2
rv_w = rv_d.rolling(5,  min_periods=1).mean()
rv_m = rv_d.rolling(22, min_periods=1).mean()
```

Three deviations from Corsi, all documented in audit F15:

| Deviation | Consequence |
|---|---|
| **Means** of squared daily returns, not Corsi's realised-variance averages | noisier proxy; the regression still works because the target and predictors share the same proxy family |
| `min_periods=1` | the first ~22 training rows use 1–4 day windows *as if* they were 22-day windows |
| Predictors are **means**, target is a **sum** | $\beta_d,\beta_w,\beta_m$ are not on textbook scale; the intercept absorbs the factor of 5 |

These do not invalidate the comparison (all models predict the same target), but they mean you must
not quote these betas next to published HAR coefficients.

### 2.3 Fitting

`sm.OLS(y_clean, sm.add_constant(X_clean)).fit()` — plain OLS, no HAC. Stored params:
`const, beta_d, beta_w, beta_m, r2` (+ `smearing_factor` in log mode).

### 2.4 Prediction

Variance mode: `preds.values`, floored at 1e-8.
Log mode: `exp(2*preds) * smearing_factor` — Duan's correction with
$\text{smearing}=\frac1N\sum e^{2e_i}$ computed on training residuals.

### 2.5 Entry point

```
python scripts/run_baselines.py            # both HAR variants + GARCH + EGARCH
```

It loads the three split parquets, fits on train, predicts validation, calls
`evaluate_forecasts` + `diebold_mariano_test`, and writes the markdown table.

---

## 3. GARCH — `GarchBaselineModel`

### 3.1 Specification (documented in the module docstring)

$$
\text{GARCH}(1,1):\ \sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2
$$
$$
\text{EGARCH}(1,1):\ \ln\sigma_t^2=\omega+\alpha\big(|z_{t-1}|-\mathbb E|z|\big)+\gamma z_{t-1}+\beta\ln\sigma^2_{t-1}
$$
$$
\text{GJR}(1,1,1):\ \sigma_t^2=\omega+\big(\alpha+\gamma\mathbb 1\{r_{t-1}<0\}\big)\varepsilon_{t-1}^2+\beta\sigma^2_{t-1}
$$

`arch` handles all three through `vol=` and `o=`. Distribution: `StudentsT` by default
(`configs/models.yaml` says `skewt`, but the config is never read — audit F12).

### 3.2 Numerics: the ×100 scaling

```python
scaled_ret = clean_ret * 100.0
...
var_preds = aligned_preds.values / 10000.0   # 100^2
```

Returns of order $10^{-2}$ make the likelihood surface badly scaled; multiplying by 100 is the `arch`
documentation's own recommendation. The variance scales by $100^2=10^4$, hence the `/10000`. This is
correct and is the single most common place people introduce a factor-of-10⁴ bug.

### 3.3 The fixed-parameter trick

For out-of-sample forecasting the code concatenates train + eval returns, calls
`am.fix(self.fitted_res.params)`, and forecasts from the last training position. This **filters** the
conditional variance through the evaluation window without re-optimising — same forecasts as refitting
if parameters are stable, roughly 2.7× faster per the docstring.

**This is the right engineering call and it should be stated in the paper:** GARCH parameters are
estimated once on 2008–2019 and held fixed; the variance state updates daily. A walk-forward-refitted
GARCH is a different (and better) baseline that is not reported.

### 3.4 5-day aggregation

$$
\widehat{RV}_{t,t+5}=\sum_{k=1}^{5}\hat\sigma^2_{t+k\mid t}
$$
by summing the `h.1…h.5` columns. Analytic for GARCH, **250-path simulation for EGARCH** (the
exponential form has no closed-form multi-step recursion).

**Audit F4:** the simulation path uses NumPy's global RNG with no seed, so EGARCH QLIKE varies
slightly on every run. GARCH is deterministic. Fix: `np.random.seed(...)` before forecasting and
record it.

### 3.5 Audit F5 — silent median fill

```python
if aligned_preds.isna().any():
    median_val = cum_var_scaled.median()
    aligned_preds = aligned_preds.fillna(median_val)
```

Missing rows (typically the final evaluation date, where a 5-step forecast does not exist) are
replaced by the **window median**. Metrics are then computed on partly fabricated forecasts, and
`n_evaluated` is not reported. This is a real methodological defect. Fix: leave `NaN`, drop those
rows from the evaluation intersection, and report the count.

### 3.6 GJR-GARCH is implemented but unused

`GJRGarchModel` subclasses `GarchBaselineModel` with `model_type="GJR-GARCH"`, has tests, and **is
never instantiated by any script.** Given that the leverage effect is *the* stylised fact of Indian
equity volatility, this is the single cheapest missing baseline: three lines in
`run_baselines.py`. It belongs in the Priority 2 list.

---

## 4. `predict_live.py` — the live path

```
python scripts/predict_live.py --origin 2026-10-23
```

Fits HAR-RV on train, predicts at the requested origin, and prints: point RV forecast, three
conformal bands, a 1-day Gaussian VaR/ES, and a regime label.

Limitations: it uses HAR-RV (not the best validation model, Random Forest), and the regime thresholds
are **hardcoded** at 15.90 / 21.03 rather than loaded from a fitted `RegimeDetector` (audit F6). If
features are rebuilt, those constants silently go stale.

---

## 5. Interface contract

All models implement `VolatilityModel` (`models/base.py`):

```python
class VolatilityModel(ABC):
    def fit(self, X, y) -> "VolatilityModel": ...
    def predict(self, X) -> np.ndarray: ...      # variance scale, strictly positive
    def get_params(self) -> dict: ...
```

The contract is what allows `evaluate_forecasts` and `diebold_mariano_test` to treat 12 heterogeneous
models identically. **`predict` must return variance, not volatility** — everything downstream assumes
it. That is the one convention a new model must not break.

---

## 6. How to modify a baseline

**Add a HAR-X (VIX as a fourth regressor)** — 10 lines:

```python
X_feats["vix"] = X["cross_vix_level"]           # already in the feature frame
X_with_const = sm.add_constant(X_feats)
```

Then rerun and DM-test against HAR-RV. This directly tests whether H1's gain is "cross-asset
information" or "non-linearity", and it is the ablation that most sharpens the report.

**Add GJR to the results table:** instantiate `GJRGarchModel(dist="StudentsT")` in
`run_baselines.py` alongside the others; no other change is needed.

---

## 7. Exercises

1. **Reproduce.** Run `python scripts/run_baselines.py`. Do you get −6.2139 for HAR-RV? If not,
   your data hash differs — check `manifest.json`.
2. **EGARCH determinism.** Run it twice and diff the QLIKE. Then add `np.random.seed(42)` and run
   twice again. Report both variances.
3. **GJR.** Add GJR-GARCH to the table. Does the leverage term improve QLIKE? Report $\gamma$ and its
   sign.
4. **Scale bug hunt.** Multiply the returns by 100 but forget the `/10000` on the way out. How far off
   is QLIKE? Explain the factor.
5. **HAR-X.** Add `cross_vix_level` as a fourth HAR regressor and DM-test against HAR-RV. How much of
   the H1 gain does a linear model recover?

---

## 8. Next

[07_MACHINE_LEARNING_MODELS.md](07_MACHINE_LEARNING_MODELS.md) — the five feature-based models and the
H1/H2 experiments.
