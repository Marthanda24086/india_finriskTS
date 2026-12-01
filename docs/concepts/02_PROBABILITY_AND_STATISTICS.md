# 02 — PROBABILITY AND STATISTICS

Every model in this repository is a statement about a conditional distribution. This file
builds the machinery: random variables → distributions → estimation → testing → dependence.

---

## 1. Random variables and distributions

A **random variable** $X$ maps outcomes to numbers. A **return** $r_t$ is a random variable
observed once per day; a **variance forecast** $\hat h_t$ is a function of past random
variables, hence itself random.

- **CDF**: $F(x)=\Pr(X\le x)$; **PDF/PMF**: $f(x)$.
- **Expectation**: $\mathbb{E}[X]=\int x f(x)dx$; **variance**:
  $\mathrm{Var}(X)=\mathbb{E}[(X-\mu)^2]=\mathbb{E}[X^2]-\mu^2$.
- **Conditional expectation**: $\mathbb{E}[X\mid\mathcal F_t]$ — the best mean-square predictor
  given information set $\mathcal F_t$ (the NSE close at $t$).

Volatility is *defined* as a conditional object:
$\sigma_t^2=\mathrm{Var}(r_t\mid\mathcal F_{t-1})$. A GARCH forecast is an estimate of that.

---

## 2. The distributions that matter here

### 2.1 Bernoulli and Binomial — VaR breaches
$B\sim\mathrm{Bernoulli}(p)$: $\Pr(B=1)=p$, $\mathbb{E}[B]=p$, $\mathrm{Var}(B)=p(1-p)$.
A VaR exception indicator is Bernoulli with $p=\alpha$. Over $T$ days the count is
$\mathrm{Binomial}(T,\alpha)$ with mean $T\alpha$ and sd $\sqrt{T\alpha(1-\alpha)}$.

**Why it matters here:** with $T=1187$ and $\alpha=0.05$, expected breaches are 59.35 with sd
7.5. Observing 20 is $(20-59.35)/7.5=-5.2$ standard deviations away — that is the qualitative
statement behind Kupiec's $p<0.0001$ in `reports/tables/phase7_risk_backtest.md`.

### 2.2 Normal
$f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$.
The VaR formula in `uncertainty/risk_metrics.py` is pure normal:
$\mathrm{VaR}_{p}=\sigma\,z_p$ with $z_{0.95}=1.6449$, and
$\mathrm{ES}_p=\sigma\,\phi(z_p)/(1-p)$ with $\phi(1.6449)=0.1031$, giving ES/VaR $=1.253$
at 95 % and $1.146$ at 99 %.

### 2.3 Student-t
With $\nu$ degrees of freedom:
$\mathrm{Var}=\nu/(\nu-2)$ for $\nu>2$. For $\nu=5$ the variance is $1.67$, so a t-distributed
return with unit scale has *more* mass beyond 3 sd than a normal.

**Why it matters here:** `GarchBaselineModel(dist="StudentsT")` is the default in
`run_baselines.py`, because NIFTY 50 daily returns have excess kurtosis of roughly 5–10.
Fitting GARCH with normal innovations systematically under-predicts tail probabilities.

### 2.4 Chi-square
If $Z_1..Z_k$ are iid $N(0,1)$ then $\sum Z_i^2\sim\chi^2_k$. Likelihood-ratio statistics are
asymptotically $\chi^2$ with df = number of restrictions. Both backtests use it:
Kupiec with 1 df, Christoffersen joint with 2 df.

### 2.5 Heavy tails, formally
A distribution is heavy-tailed if $\Pr(|X|>x)\sim x^{-\alpha}$ with finite $\alpha$
(power-law tail). Consequences: the sample variance is a poor estimator, kurtosis may not
exist, and confidence intervals based on $\pm1.96\sigma$ under-cover.

---

## 3. Conditional probability and Bayes

$$
\Pr(A\mid B)=\frac{\Pr(A\cap B)}{\Pr(B)},
\qquad
\Pr(\theta\mid y)\propto \Pr(y\mid\theta)\Pr(\theta).
$$

The left form is how you reason forward (given regime, what is the variance?); the right form is
how you reason backward (given observed returns, what is the regime?). The project uses the
forward form (`RegimeDetector.classify`) and *not* the backward form — there is no HMM or
Bayesian posterior in the codebase (audit F20). See
[11_BAYESIAN_MODELLING.md](11_BAYESIAN_MODELLING.md) for what that would require.

---

## 4. Covariance, correlation, beta

$$
\mathrm{Cov}(X,Y)=\mathbb{E}[(X-\mu_X)(Y-\mu_Y)],\quad
\rho=\frac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}\in[-1,1],
\quad
\beta_{Y|X}=\frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(X)} .
$$

Note $\beta$ is *not* symmetric and *not* bounded. In `cross_asset.py`:

```python
roll_cov = target_returns.rolling(window=w).cov(bank_ret)
feats[f"{prefix}_bank_corr_{w}d"] = target_returns.rolling(window=w).corr(bank_ret)
feats[f"{prefix}_bank_beta_{w}d"] = roll_cov / roll_var_target.replace(0, np.nan)
```

**Worked example.** Over 20 days, $\mathrm{Cov}=1.2\times10^{-4}$,
$\mathrm{Var}(r_{\text{nifty}})=1.5\times10^{-4}$, $\mathrm{Var}(r_{\text{bank}})=2.0\times10^{-4}$.
Then $\beta=0.8$, $\rho = 1.2/\sqrt{1.5\cdot2.0}=0.693$. Interpretation: banks move 0.8 % for
each 1 % NIFTY move; 48 % of bank variance is explained by the index.

**Financial point:** $\rho\to1$ in crises. Diversification fails exactly when you need it, which
is why correlation is a *volatility* feature, not just a portfolio statistic.

---

## 5. Sampling, estimators, and why $n$ is small here

An **estimator** $\hat\theta$ is a function of the sample. Properties:
- unbiased: $\mathbb{E}[\hat\theta]=\theta$;
- consistent: $\hat\theta\to\theta$ as $n\to\infty$;
- efficient: minimum variance among unbiased estimators.

Sample variance with $n-1$ is unbiased for iid data; under heteroskedasticity it estimates
*unconditional* variance, not the conditional one you want.

**The effective-sample problem.** 2 869 daily rows with a 5-day overlapping target give
$\approx 2869/5 \approx 574$ non-overlapping observations. Every deep model in this project is
estimated on ~574 effective units of information. This is the single most important statistical
fact for interpreting H3, and it is why the Transformers lose.

---

## 6. Maximum likelihood

$$
\hat\theta_{\text{MLE}}=\arg\max_\theta \sum_{t=1}^{T}\ln f(y_t\mid \theta,\mathcal F_{t-1}).
$$

For GARCH with normal innovations,
$\ln f = -\tfrac12\ln(2\pi) - \tfrac12\ln h_t - \tfrac12 \epsilon_t^2/h_t$, so maximising the
likelihood is equivalent to minimising $\sum(\ln h_t + \epsilon_t^2/h_t)$ — **QLIKE again**.
This is not a coincidence: QLIKE *is* the Gaussian likelihood up to constants, which is one of
the reasons it is the natural loss for variance models.

**Worked example.** Two observations with $h=(1,4)$ and $\epsilon^2=(1,4)$:
$\sum(\ln h + \epsilon^2/h) = (0+1)+(1.386+1)=3.386$. Swap to $h=(4,1)$: $(1.386+0.25)+(0+4)=5.636$.
The first parameterisation fits far better, and the asymmetry is visible.

`arch` performs this maximisation numerically; `GarchBaselineModel.fit` stores
`loglikelihood`, `aic`, `bic`.

---

## 7. Confidence intervals, hypothesis tests, p-values

A **95 % CI** for $\hat\theta$ is an interval that would contain the true value in 95 % of
repeated samples. A **p-value** is $\Pr(\text{data at least this extreme}\mid H_0)$ — it is
*not* the probability that $H_0$ is true, and it is not the probability you are wrong.

The project's test battery:

| Test | Null | Statistic | df | Where |
|---|---|---|---|---|
| Diebold–Mariano | equal expected loss | $\bar d/\sqrt{\widehat{\mathrm{LRV}}/T}$ | normal | `models/evaluation.py` |
| Kupiec POF | hit rate $=\alpha$ | LR | 1 | `uncertainty/risk_metrics.py` |
| Christoffersen ind. | hits independent | LR | 1 | same |
| Christoffersen CC | both | LR_pof + LR_ind | 2 | same |
| Spearman rank | no monotone association | $\rho_s$ | — | `regimes/evaluation.py` |

**Multiple testing.** At $\alpha=0.05$ with 12 models, ~0.6 false positives are expected by
chance. The project runs many pairwise DM tests and applies no correction (audit F9). If you
report "significant at 5 %", state how many tests you ran.

---

## 8. Bootstrap

The bootstrap replaces theory with resampling. For a statistic $\hat\theta$:

1. draw $B$ resamples with replacement;
2. recompute $\hat\theta_b$;
3. use the empirical quantiles of $\{\hat\theta_b\}$ as the interval.

**Block bootstrap** is required for dependent data: resample *blocks* of length $\ell > $ the
dependence horizon (for a 5-day overlapping target, $\ell \ge 5$, typically 10–20). An iid
bootstrap on autocorrelated loss differentials underestimates the variance and produces
intervals that are far too narrow.

The repo has **no** bootstrap (audit F9). Adding one is a 30-line function; recipe in
[research/07_STATISTICAL_INFERENCE.md](../research/07_STATISTICAL_INFERENCE.md) §3.

---

## 9. Dependence: autocorrelation and heteroskedasticity

**Autocorrelation** at lag $k$: $\rho_k=\mathrm{Corr}(X_t,X_{t-k})$.
**Heteroskedasticity**: $\mathrm{Var}(X_t\mid\mathcal F_{t-1})$ varies with $t$.

The two stylised facts this project is built on:

1. Returns are nearly uncorrelated: $\rho_k(r)\approx 0$ for $k\ge1$.
2. Squared/absolute returns are strongly autocorrelated: $\rho_k(r^2)$ decays slowly, roughly
   hyperbolically ("long memory").

An AR(1) on returns finds nothing. An AR(1) on $r_t^2$ finds a lot. That is the entire reason
the target is variance, and `models/har.py` regresses future variance on past variance at three
horizons precisely because of fact 2.

**Why the Gaussian iid model fails financially** — four independent reasons:

| Stylised fact | Gaussian iid predicts | Reality (NIFTY 50) |
|---|---|---|
| Fat tails | kurtosis 3 | kurtosis ~8–12 |
| Volatility clustering | no autocorrelation in $r^2$ | strong, slowly decaying |
| Leverage asymmetry | symmetric | negative shocks raise vol more |
| Aggregational Gaussianity | normal at all horizons | only approximately at monthly+ |

Use `reports/figures/nifty50_return_distribution.png` and
`nifty50_acf_stylised_facts.png` to see all four.

---

## 10. Project exercises

1. **Binomial sanity check.** From `reports/tables/phase7_risk_backtest.md`, take the 95 % VaR
   observation count and breaches. Compute the exact binomial two-sided p-value for
   $H_0:p=0.05$ and compare with the reported Kupiec p-value. They should be close (Kupiec is
   the likelihood-ratio approximation).
2. **Kurtosis.** Load `data/interim/aligned_daily.parquet`, compute log returns on
   `target_close`, and report skew, kurtosis, and the empirical frequency of $|r|>4\hat\sigma$.
3. **Beta instability.** Compute `cross_bank_beta_20d` for 2008 and for 2017. Explain the
   difference in terms of crisis correlation.
4. **t vs normal.** Fit the same GARCH(1,1) with `dist="normal"` and `dist="StudentsT"` and
   compare log-likelihood and the resulting 5-day forecasts. Which is more conservative?

---

## 11. Connections

- Distribution assumptions → [05_VOLATILITY_MODELLING.md](05_VOLATILITY_MODELLING.md)
- Likelihood and diagnostics → [06_ECONOMETRICS.md](06_ECONOMETRICS.md)
- Interval coverage without distributional assumptions →
  [15_CONFORMAL_PREDICTION.md](15_CONFORMAL_PREDICTION.md)
- Tail risk and backtests → [16_FINANCIAL_RISK_MEASUREMENT.md](16_FINANCIAL_RISK_MEASUREMENT.md)
