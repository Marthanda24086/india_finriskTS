# 11 — BAYESIAN MODELLING

> **Status in this project: 📋 NOT IMPLEMENTED.** No priors, no posteriors, no MCMC, no PyMC/Stan
> dependency. What *is* implemented is a **quantile-threshold regime classifier**
> (`regimes/detector.py`) and **rolling conformal intervals** (`uncertainty/conformal.py`) — both of
> which are Bayesian in spirit and neither of which estimates a posterior. This file explains the
> framework, then exactly where the project stops.

---

## 1. The idea in one paragraph

Frequentist statistics asks "what would happen across repeated samples if the parameter were
fixed?" Bayesian statistics asks "given what I have seen, what should I believe about the
parameter?" You write down a prior $p(\theta)$, a likelihood $p(y\mid\theta)$, and Bayes' theorem
gives the posterior $p(\theta\mid y)$. Everything downstream — predictions, intervals, model
comparison — is an integral against that posterior. The price is that you must specify a prior and
compute an integral; the payoff is that uncertainty about *parameters* propagates into uncertainty
about *forecasts*, which is exactly what a risk application needs.

---

## 2. Bayes' theorem and its three uses

$$
p(\theta\mid y)=\frac{p(y\mid\theta)\,p(\theta)}{p(y)},\qquad
p(y)=\int p(y\mid\theta)p(\theta)\,d\theta .
$$

| Use | Posterior object | In this project's domain |
|---|---|---|
| **Parameter estimation** | $p(\beta\mid \text{data})$ for a HAR regression | gives a credible interval on $\beta_{VIX}$ instead of a standard error |
| **Latent-state inference** | $p(s_t\mid y_{1:t})$ for a regime indicator | the filtering distribution of the HMM — see [12](12_MARKET_REGIME_DETECTION.md) |
| **Prediction** | $p(y_{t+5}\mid y_{1:t})=\int p(y_{t+5}\mid\theta)p(\theta\mid y_{1:t})d\theta$ | a *predictive* distribution, i.e. a forecast with honest width |

The third row is the one that matters for H6/H7: a Bayesian predictive distribution is
automatically wider than a plug-in forecast, because it includes parameter uncertainty.

---

## 3. Conjugate example you can do on paper

Normal likelihood with known variance, normal prior:
$$
y_i\sim N(\mu,\sigma^2),\quad \mu\sim N(\mu_0,\tau_0^2).
$$
Then
$$
\mu\mid y \sim N\!\left(\frac{\frac{\mu_0}{\tau_0^2}+\frac{n\bar y}{\sigma^2}}{\frac1{\tau_0^2}+\frac{n}{\sigma^2}},\ \frac{1}{\frac1{\tau_0^2}+\frac{n}{\sigma^2}}\right).
$$
Read it as **precision-weighted averaging**: $\text{precision}=\text{prior precision}+n\times\text{data precision}$.

**Worked numbers.** $\mu_0=0$, $\tau_0^2=1$, $\sigma^2=1$, $n=25$, $\bar y=0.4$:
$$
\text{prior prec}=1,\quad \text{data prec}=25,\quad \text{post prec}=26,\quad
\tau^2_{\text{post}}=1/26\approx0.0385,
$$
$$
\mu_{\text{post}}=\frac{0+25\times0.4}{26}=0.3846,\qquad \sigma_{\text{post}}=0.196.
$$
The data pull the prior 96 % of the way. With $n=4$ instead, $\mu_{\text{post}}=0.32$ and
$\sigma_{\text{post}}=0.447$ — the prior still matters. That ratio is the whole argument for
priors on small financial samples.

---

## 4. Why this applies directly to the project's weaknesses

The audit lists several places where a Bayesian treatment would have produced a *better-posed*
answer than what the code does:

| Audit finding | What the code does | Bayesian alternative |
|---|---|---|
| **F15** HAR partial windows (`min_periods=1`) | first 22 rows use 1-day windows as if 22-day | hierarchical prior on $\beta_m$ shrinkning early rows toward the pooled fit |
| **F5** median imputation of missing GARCH forecasts | fabricates a value | treat missing as latent, marginalise |
| **F8** H5 verdict from a rank correlation | arbitrary 0.90 threshold | posterior probability that the ranking reverses |
| **F18** conformal coverage claimed as a guarantee | empirical coverage only | Bayesian calibration with an explicit model of drift |
| **F12** no hyper-parameter search | fixed $\alpha$, fixed depth | marginal likelihood / evidence to select $\alpha$ |

None of these requires MCMC on a laptop — the HAR regression is 4 parameters, so a Laplace
approximation or a grid is enough.

---

## 5. Bayesian regression, concretely

Model: $y=X\beta+\varepsilon$, $\varepsilon\sim N(0,\sigma^2I)$, prior $\beta\sim N(0,\tau^2I)$.
Posterior is Gaussian:
$$
\beta\mid y \sim N\!\big((X^\top X+\lambda I)^{-1}X^\top y,\ \sigma^2(X^\top X+\lambda I)^{-1}\big),
\qquad \lambda=\frac{\sigma^2}{\tau^2}.
$$

**Notice what that is:** ridge regression's point estimate, with a covariance matrix attached.
This is the cleanest bridge in the whole project — `LinearVolatilityModel(model_type="ridge")` is
the posterior *mode* of a Bayesian linear model with a Gaussian prior. The difference is that ridge
throws away $(X^\top X+\lambda I)^{-1}$, and therefore throws away the uncertainty.

```python
# Ridge gives the mean; the posterior gives the spread.
import numpy as np
XtX = X.T @ X
lam = 1.0
beta_hat = np.linalg.solve(XtX + lam*np.eye(X.shape[1]), X.T @ y)
sigma2 = np.mean((y - X @ beta_hat)**2)
cov = sigma2 * np.linalg.inv(XtX + lam*np.eye(X.shape[1]))
se = np.sqrt(np.diag(cov))           # credible intervals for every coefficient
```

Run that on the 65-feature ML design matrix and the standard errors will be large for the collinear
volatility block — which is the *correct* statement about that data, and something the current
report cannot say.

---

## 6. Latent variables and the HMM

A regime model is a Bayesian latent-variable model: the state $s_t$ is never observed, only
inferred. The forward algorithm computes $p(s_t\mid y_{1:t})$; the backward pass adds future
information to get $p(s_t\mid y_{1:T})$ (smoothing). The distinction between filtering and
smoothing is a *leakage* distinction, and it is the single most important practical point in
[12](12_MARKET_REGIME_DETECTION.md): smoothing uses the future, so a backtest that uses smoothed
states is not implementable.

---

## 7. Computation

| Method | When | Cost on this machine |
|---|---|---|
| **Conjugate / closed form** | linear-Gaussian models | microseconds |
| **Laplace approximation** | smooth posterior, moderate dimension | one Hessian, ~ms |
| **Grid / quadrature** | ≤ 3 parameters (e.g. HAR's $\beta$'s) | trivial |
| **MCMC (Metropolis, NUTS)** | non-conjugate, low dimension | seconds–minutes on CPU; PyMC/Stan not installed |
| **Variational inference** | larger models | needs a library |
| **Particle filter** | online latent state, non-linear | ~100 lines of NumPy, fast at $n=1$ |

For this project's scale, **grid + Laplace is enough**, and both are ~50 lines of NumPy with no new
dependency. Adding PyMC for a 4-parameter HAR would be over-engineering (Rule R10).

---

## 8. What Bayesian methods would buy the research programme

1. **Honest intervals.** A posterior predictive interval for $RV_{t,t+5}$ has a stated model and
   therefore a stated failure mode, unlike conformal's exchangeability assumption which is violated
   by construction here (audit F18).
2. **Model comparison without test-set peeking.** Marginal likelihood lets you compare HAR vs
   HAR-X on the training data alone — no validation set consumed.
3. **Regime probabilities instead of hard labels.** $p(\text{turbulent}\mid y_{1:t})=0.62$ is more
   useful to a risk process than `regime = "turbulent"`, and it is what a threshold rule throws away.
4. **Shrinkage for free.** The prior is the mechanism; no separate regularisation story needed.

---

## 9. Exercises

1. **Conjugate update.** Redo §3 with $n=100$, $\bar y=0.05$. How much does the prior move the
   answer? At what $n$ is the prior negligible?
2. **Ridge ↔ Bayes.** Fit `LinearVolatilityModel("ridge", alpha=1.0)` and compute the posterior
   covariance for the same $\lambda$. Report 95 % credible intervals for `vol_past_rv_5d` and
   `cross_vix_level`. Which is tighter, and why?
3. **Laplace on HAR.** Take `HarRvModel`'s fitted coefficients; compute the Hessian of the
   log-posterior numerically (finite differences); invert it for an approximate covariance. Compare
   the diagonal with statsmodels' standard errors.
4. **Prior sensitivity.** Fit a Bayesian HAR with $\tau\in\{0.1,1,10\}$. Does the validation QLIKE
   change? A model whose conclusions flip with the prior is not identified.
5. **Filter, don't smooth.** Implement a 2-state Gaussian HMM forward pass in NumPy, and show that
   the filtered regime probability at $t$ differs from the smoothed one. Quantify the difference
   around March 2020.

---

## 10. References

- Gelman, A., Carlin, J., Stern, H., Dunson, D., Vehtari, A. & Rubin, D. (2013).
  *Bayesian Data Analysis*, 3rd ed. CRC Press.
- Murphy, K. (2022). *Probabilistic Machine Learning: An Introduction*. MIT Press.
  Free: <https://probml.github.io/pml-book/book1.html>
- Bishop, C. (2006). *Pattern Recognition and Machine Learning*, ch. 3. Springer.
- Hoerl, A. & Kennard, R. (1970). Ridge Regression. *Technometrics* 12(1).
- Rabiner, L. (1989). A Tutorial on Hidden Markov Models. *Proc. IEEE* 77(2).
- Betancourt, M. (2017). A Conceptual Introduction to Hamiltonian Monte Carlo. arXiv:1701.02434.

---

## 11. Next

[12_MARKET_REGIME_DETECTION.md](12_MARKET_REGIME_DETECTION.md) — HMMs in full, and the
filtering/smoothing distinction that decides whether a backtest is honest.
