# 06 — FINANCIAL ECONOMETRICS

Econometrics is where statistics meets identification: which parameter can actually be
estimated from which data, under which assumptions, and how do you know the model is adequate?

---

## 1. Time-series regression

$$
y_t=\beta_0+\sum_{j=1}^{k}\beta_j x_{j,t}+u_t,\qquad
\hat\beta=(X^\top X)^{-1}X^\top y .
$$

The classical assumptions (Gauss–Markov) are: linearity, no perfect collinearity,
$\mathbb E[u_t\mid X]=0$, homoskedasticity, no serial correlation. In financial time series:

| Assumption | Often violated because | Consequence |
|---|---|---|
| $\mathbb E[u_t\mid X]=0$ | lagged dependent variables + autocorrelated errors | biased $\hat\beta$ in finite samples |
| Homoskedasticity | volatility clustering | wrong standard errors |
| No serial correlation | overlapping targets | **severely** understated SEs |
| Normality | fat tails | invalid exact tests (asymptotics still OK) |

**Overlapping targets are the dominant problem in this project.** With a 5-day target observed
daily, $u_t$ and $u_{t+1}$ share 4 of 5 return days, so $\mathrm{Corr}(u_t,u_{t+1})\approx0.8$.
OLS coefficients stay consistent but the *inference* is wrong unless you use HAC standard
errors. This is why every comparison in this project uses the Diebold–Mariano test with a
Bartlett kernel at $q=4$ rather than a paired t-test (DECISIONS.md D10).

---

## 2. AR, MA, ARMA, ARIMA

| Model | Equation | Signature | Use |
|---|---|---|---|
| AR($p$) | $y_t=c+\sum_{i=1}^p\phi_i y_{t-i}+\epsilon_t$ | PACF cuts at $p$ | persistence in variance |
| MA($q$) | $y_t=\mu+\epsilon_t+\sum_{j=1}^q\theta_j\epsilon_{t-j}$ | ACF cuts at $q$ | shock decay |
| ARMA($p,q$) | both | both decay | stationary series |
| ARIMA($p,d,q$) | ARMA on $\Delta^d y$ | — | non-stationary series |
| ARCH($q$) | $\sigma_t^2=\omega+\sum\alpha_i\epsilon^2_{t-i}$ | ACF of $r^2$ | heteroskedasticity |
| GARCH($p,q$) | §[05](05_VOLATILITY_MODELLING.md) | — | volatility |

**Stationarity conditions.** AR(1) is stationary iff $|\phi|<1$, with
$\mathrm{Var}(y)=\sigma^2_\epsilon/(1-\phi^2)$. For AR($p$), all roots of
$1-\phi_1z-\dots-\phi_pz^p=0$ must lie outside the unit circle.

**Invertibility.** MA($q$) is invertible iff all roots of $1+\theta_1z+\dots=0$ lie outside the
unit circle; this lets you write it as an infinite AR, which is what makes estimation and
forecasting well-defined.

Neither AR nor ARMA is used as a *model* in this repository. They matter because:
- the HAR model is a restricted AR(22) with three aggregated lags;
- the MA(4) structure of the loss differential is an MA process by construction;
- `arch` fits a constant-mean AR(0) equation for the returns.

---

## 3. Maximum likelihood for GARCH, in practice

The Gaussian log-likelihood for $T$ observations:
$$
\ell(\theta)=-\frac{T}{2}\ln(2\pi)-\frac12\sum_{t=1}^{T}\ln h_t(\theta)-\frac12\sum_{t=1}^{T}\frac{\epsilon_t^2}{h_t(\theta)} .
$$

Two things make this hard:

1. **$h_t$ is a recursion, not a formula.** $h_t$ depends on all past $\epsilon$ and $h$, so
   evaluating $\ell$ requires a filter pass. The gradient is obtained by numerical
   differentiation or by the analytic recursion of the score.
2. **Constraints and bounds.** $\omega>0$, $\alpha,\beta\ge0$, $\alpha+\beta<1$; for
   Student-t, $\nu>2$; for skew-t, $|\lambda|<1$. `arch` implements these via reparameterisation
   and bounds, not by penalty.

**Numerical practice in `garch.py`:**
```python
scaled_ret = clean_ret * 100.0          # returns in % -> O(1) magnitudes
am = arch_model(scaled_ret, mean="Constant", vol=vol_type, p=..., o=..., q=..., dist=..., rescale=False)
res = am.fit(disp="off", show_warning=False)
...
var_preds = aligned_preds.values / 10000.0   # back to decimal variance
```
Scaling by 100 is not cosmetic: starting values derived from unscaled data are so tiny that
BFGS takes many iterations or terminates prematurely.

**Local optima.** GARCH likelihoods are usually well-behaved but not globally concave. Always
check that the fitted $\alpha+\beta<1$ and that the reported convergence flag is success. None
of the scripts check convergence — a small robustness gap.

---

## 4. Diagnostics: is the model adequate?

A volatility model is adequate if its **standardised residuals** $z_t=\epsilon_t/\hat\sigma_t$
behave like the assumed innovation distribution.

### 4.1 Standardised residuals
```python
z = res.resid / res.conditional_volatility     # arch: resid is eps, conditional_volatility is sigma_t
```

Checks:
- **mean ≈ 0, variance ≈ 1**;
- **no remaining ARCH**: ACF of $z_t^2$ insignificant;
- **no remaining autocorrelation**: ACF of $z_t$ insignificant;
- skew ≈ 0 and kurtosis ≈ the assumed (3 for normal, $\nu/(\nu-2)$-scaled for t).

### 4.2 Ljung–Box
$$
Q_k=T(T+2)\sum_{j=1}^{k}\frac{\hat\rho_j^2}{T-j}\ \sim\ \chi^2_{k-m},
$$
where $m$ is the number of estimated ARMA parameters. Applied to $z_t$ (mean adequacy) and
$z_t^2$ (variance adequacy). Rejecting on $z_t^2$ means the volatility equation is
misspecified — add lags, or switch to EGARCH/GJR/HAR.

### 4.3 ARCH-LM (Engle's test)
Regress $z_t^2$ on $q$ of its own lags; the statistic is $TR^2\sim\chi^2_q$. $H_0$: no ARCH
effects. Before fitting, rejecting is the justification for GARCH. After fitting, rejecting is
a failure.

### 4.4 Sign and size bias tests
Leverage effects show up as correlation between $z_t^2$ and $z_{t-1}$ (sign bias) and between
$z_t^2$ and $z_{t-1}^2$ (size bias). EGARCH/GJR should remove them; symmetric GARCH will not.

**Status in this repo:** none of these diagnostics are implemented. `get_params()` returns
AIC/BIC/log-likelihood only. This is a legitimate research gap and a cheap upgrade — see
[../operations/08_UPGRADING_THE_PROJECT.md](../operations/08_UPGRADING_THE_PROJECT.md) P1.4.

---

## 5. Model comparison

### 5.1 Information criteria
$$
\mathrm{AIC}=-2\ell+2k,\qquad \mathrm{BIC}=-2\ell+k\ln T .
$$
Both penalise parameters; BIC penalises more. Use them to compare **nested** volatility
specifications on the same sample, not to compare models on different targets or scales. Never
compare the AIC of a GARCH fitted on returns with the AIC of a HAR fitted on RV — different
likelihoods.

### 5.2 Out-of-sample comparison
The only comparison that matters for forecasting. Two forecasts, one loss, one test:

$$
d_t=L(y_t,\hat h_{A,t})-L(y_t,\hat h_{B,t}),\qquad
\text{DM}=\frac{\bar d}{\sqrt{\widehat{\mathrm{LRV}}/T}} .
$$

The long-run variance $\widehat{\mathrm{LRV}}$ must be HAC because $d_t$ inherits the MA(4)
structure induced by overlapping targets:
$$
\widehat{\mathrm{LRV}}=\hat\gamma_0+2\sum_{j=1}^{q}\Big(1-\frac{j}{q+1}\Big)\hat\gamma_j,\qquad q=h-1=4 .
$$
That is exactly `diebold_mariano_test(...)` in `models/evaluation.py`. Sign convention: a
**positive** statistic means A has higher loss, i.e. **B is better**.

### 5.3 Why not just compare QLIKE point estimates?
Because differences of 0.01 in QLIKE are meaningless without a standard error. The table in
`reports/tables/phase4_ml_results.md` shows differences of ~0.08 with p-values from 0.002 to
0.74 — only the test tells you which differences are real.

---

## 6. What "econometric" buys you that ML does not

| Property | HAR/GARCH | LightGBM |
|---|---|---|
| Parameter interpretation | each $\beta$ has a meaning | none |
| Long-run variance implied | $\omega/(1-\alpha-\beta)$ | no closed form |
| Multi-step aggregation | analytic | direct multi-horizon only |
| Theoretical forecast comparison | Patton-consistent | same loss, no theory |
| Behaviour out of sample | mean-reverts, bounded | can extrapolate flatly, poorly |
| Sample requirement | ~250 obs | ~2 000+ for 65 features |
| Failure mode | misspecification | overfitting |

The H2 result in this project says trees win on QLIKE *by 0.08* on 498 observations. That is a
real but modest gain, and it comes with the loss of all interpretability. A serious production
system uses both and blends by regime — which is what `reports/FINAL_REPORT.md` §4 recommends.

---

## 7. Mapping to code

| Concept | Symbol | File |
|---|---|---|
| OLS with intercept | `sm.OLS(y, sm.add_constant(X)).fit()` | `models/har.py` |
| Numerical MLE + constraints | `arch_model(...).fit()` | `models/garch.py` |
| Fixed-parameter filtering | `am.fix(self.fitted_res.params)` | `models/garch.py` |
| HAC variance / DM | `diebold_mariano_test` | `models/evaluation.py` |
| Information criteria | `res.aic`, `res.bic`, `res.loglikelihood` | `models/garch.py` |
| Diagnostics | **absent** | — |

---

## 8. The fixed-parameter trick (worth understanding)

Naively, evaluating a GARCH model over 498 out-of-sample days requires 498 MLE refits. Instead
`garch.py` fits once on the training set, then *filters* the variance recursion through the
evaluation period with parameters held fixed:

```python
combined = concat([train_returns, eval_returns]).sort_index()
am = arch_model(combined * 100, ...)
res_fixed = am.fix(self.fitted_res.params)      # no optimisation
f = res_fixed.forecast(start=len(train)-1, horizon=5)
```

This is a **conditional** forecasting scheme: parameters from 2008–2019, state updated daily.
It is 2.7× faster than refitting and is a defensible design (parameter stability is assumed),
but it is *not* walk-forward. Say so when you describe results: "static parameters, dynamic
state", not "rolling estimation".

---

## 9. Exercises

1. **HAC intuition.** Simulate $T=500$ overlapping 5-day targets from iid returns, regress on a
   constant, and compute both OLS and Newey–West standard errors. By what factor does the naive
   SE understate the truth?
2. **Diagnostics.** Fit GARCH(1,1)-t on the training returns, then run Ljung–Box on $z_t$ and
   $z_t^2$ at 10 lags and ARCH-LM at 5 lags. Report both p-values.
3. **Sign bias.** Regress $z_t^2$ on $\mathbf 1\{z_{t-1}<0\}$. Is the coefficient significant?
   Compare GARCH and GJR-GARCH on the same data.
4. **Aggregation error.** Using the fitted parameters, compute the 5-day cumulative forecast both
   analytically and by ×5, for the most stressed date in validation. Report the percentage gap.
5. **DM sign.** Take `runs/ml_validation_preds.parquet`, compare Ridge to HAR-RV with
   `diebold_mariano_test`, and confirm the sign convention matches the reported table.

---

## 10. Next

[07_MACHINE_LEARNING.md](07_MACHINE_LEARNING.md) — what changes when you replace the parametric
variance equation with a learned function of 65 features.
