# 05 — VOLATILITY MODELLING

This is the mathematical core of the project. Everything else (features, regimes, conformal
bands, VaR) is downstream of one object: an estimate of the conditional variance of tomorrow's
return, aggregated over five days.

---

## 1. What "volatility" means

Volatility is not observed. It is a **latent** conditional standard deviation:

$$
r_t=\mu_t+\epsilon_t,\qquad \epsilon_t=\sigma_t z_t,\qquad z_t\sim D(0,1),
\qquad \sigma_t^2=\mathrm{Var}(r_t\mid\mathcal F_{t-1}).
$$

Four distinct quantities are routinely confused:

| Quantity | Definition | Observable? | Used here as |
|---|---|---|---|
| Conditional variance | $\sigma_t^2$ | no | the estimand |
| Realised variance | $\sum_i r_{t+i}^2$ over a window | yes (noisy) | target $RV_{t,t+5}$ |
| Historical/rolling volatility | $\hat\sigma_t(w)$ from a window | yes | feature |
| Implied variance | from option prices | yes | India VIX |

The target is a **proxy**, not the estimand. That distinction drives the loss-function choice
(§7).

---

## 2. Realised variance, and close-to-close vs high-frequency

With $M$ intraday returns per day,
$$
RV_t^{(M)}=\sum_{j=1}^{M}r_{t,j}^2 \;\xrightarrow[M\to\infty]{}\; \int_t^{t+1}\sigma^2(s)\,ds
\quad\text{(quadratic variation)}.
$$
So with high-frequency data, $RV$ is a *consistent* estimator of latent integrated variance.

**Here $M=1$.** The project uses daily close-to-close returns only, so
$RV_{t,t+5}=\sum_{i=1}^5 r_{t+i}^2$ is a **very noisy** estimator:

- Its sampling error is large: $\mathrm{Var}(r^2)=2\sigma^4$ under conditional normality, so the
  relative standard error of a single $r^2$ is $\sqrt2\approx141\%$;
- it includes the overnight gap, which is a large share of daily variance;
- five of them average down the noise by $\sqrt5$ but not enough.

Two consequences:
1. **Use QLIKE, not MSE**, because QLIKE ranks forecasts consistently even with a noisy proxy
   (§7).
2. **Add range-based proxies** (Parkinson, Garman–Klass) as robustness checks — they use intraday
   high/low and are 3–5× more efficient than close-to-close for a diffusion.

### Range-based estimators

**Parkinson (1980)**:
$$
\hat\sigma^2_{P,t}=\frac{(\ln H_t-\ln L_t)^2}{4\ln 2},\qquad \mathbb E[\hat\sigma^2_P]=\sigma^2\ \text{(no drift, no jumps)}.
$$

**Garman–Klass (1980)**:
$$
\hat\sigma^2_{GK,t}=0.5(\ln H_t-\ln L_t)^2-(2\ln2-1)(\ln C_t-\ln O_t)^2 .
$$
Both assume a driftless Brownian motion within the day and no opening jump; both are biased
downwards when there are jumps or overnight gaps.

In code: `targets/realised_volatility.py::compute_parkinson_variance` and
`compute_garman_klass_variance`, both summed over the future 5 days. `build_volatility_features`
computes a *trailing* Parkinson vol (`vol_parkinson_5d`, `vol_parkinson_20d`) as a feature.

---

## 3. ARCH(1) — where it all starts

Engle (1982). Let $\epsilon_t=\sigma_t z_t$ with
$$
\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2 .
$$
Interpretation: today's variance is a constant plus a fraction of yesterday's squared shock.

- Unconditional variance: $\mathbb E[\epsilon_t^2]=\omega/(1-\alpha)$, requires $0\le\alpha<1$.
- A large shock raises tomorrow's variance — clustering, mechanically.
- **Fails**: it is not mean-reverting fast enough, needs many lags, and cannot produce the
  observed persistence with one parameter.

---

## 4. GARCH(1,1) — the full derivation

Bollerslev (1986):
$$
\boxed{\;\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2+\beta\sigma_{t-1}^2\;}
\qquad \omega>0,\ \alpha\ge0,\ \beta\ge0,\ \alpha+\beta<1 .
$$

### 4.1 Parameter interpretation

| Parameter | Meaning | Typical daily equity value |
|---|---|---|
| $\omega$ | baseline variance floor (long-run target × $(1-\alpha-\beta)$) | tiny, ~$10^{-6}$ |
| $\alpha$ | **ARCH** / reaction: weight on yesterday's surprise | 0.05–0.12 |
| $\beta$ | **persistence**: weight on yesterday's variance | 0.85–0.93 |
| $\alpha+\beta$ | total persistence; 1 = IGARCH (no mean reversion) | 0.96–0.99 |

Half-life of a variance shock: $h_{1/2}=\ln(0.5)/\ln(\alpha+\beta)$. At 0.97 it is ~23 trading
days; at 0.99 it is ~69.

### 4.2 Unconditional (long-run) variance

Take expectations, using $\mathbb E[\epsilon_{t-1}^2]=\mathbb E[\sigma_{t-1}^2]$ at stationarity:
$$
\mathbb E[\sigma^2]=\omega+(\alpha+\beta)\mathbb E[\sigma^2]
\;\Longrightarrow\;
\bar\sigma^2=\frac{\omega}{1-\alpha-\beta}.
$$
This is the level the forecast reverts to, and the reason naive "multiply the 1-day forecast by
5" is wrong for horizons beyond a few days.

### 4.3 Deriving the $h$-step forecast (this is what the code does)

Write the variance recursion in terms of the *innovation* $\epsilon^2$, using
$\epsilon_t^2=\sigma_t^2z_t^2$ so $\mathbb E[\epsilon_t^2\mid\mathcal F_{t-1}]=\sigma_t^2$. Then
$$
\sigma_{t+1}^2=\omega+\alpha\epsilon_t^2+\beta\sigma_t^2
\quad\Longrightarrow\quad
\mathbb E_t[\sigma_{t+h}^2]=\omega+(\alpha+\beta)\,\mathbb E_t[\sigma_{t+h-1}^2]
$$
because $\mathbb E_t[\epsilon_{t+h-1}^2]=\mathbb E_t[\sigma_{t+h-1}^2]$. Recursing:
$$
\mathbb E_t[\sigma_{t+h}^2]
=\bar\sigma^2+(\alpha+\beta)^{h-1}\big(\sigma_{t+1}^2-\bar\sigma^2\big).
$$
And the cumulative $H$-day variance (the project's target) is
$$
\mathbb E_t\Big[\sum_{h=1}^{H}\sigma_{t+h}^2\Big]
=H\bar\sigma^2+\big(\sigma_{t+1}^2-\bar\sigma^2\big)\sum_{h=1}^{H}(\alpha+\beta)^{h-1}.
$$
The geometric sum is $\frac{1-(\alpha+\beta)^H}{1-(\alpha+\beta)}$.

### 4.4 Worked example

$\omega=2\times10^{-6}$, $\alpha=0.08$, $\beta=0.90$, so $\alpha+\beta=0.98$ and
$\bar\sigma^2=2\times10^{-6}/0.02=1\times10^{-4}$ (daily vol 1 %, annual 15.9 %).
Suppose today's $\sigma_{t+1}^2=4\times10^{-4}$ (a stressed day, 2 % daily vol).

| $h$ | $\mathbb E_t[\sigma^2_{t+h}]$ |
|---|---|
| 1 | $4.00\times10^{-4}$ |
| 2 | $1+0.98(3)=3.94\times10^{-4}$ |
| 3 | $1+0.98^2(3)=3.88\times10^{-4}$ |
| 4 | $3.82\times10^{-4}$ |
| 5 | $3.77\times10^{-4}$ |

5-day sum $=1.941\times10^{-3}$. Naive "×5" would give $2.0\times10^{-3}$ — a 3 % overstatement
here, and a much larger error when $\alpha+\beta$ is small or the shock is bigger. The direction
is always: naive multiplication **over**states cumulative variance when you are above the
long-run level, and **under**states it when you are below.

**In code**: `GarchBaselineModel.predict` uses `res.forecast(horizon=5, method="analytic")`,
then sums the `h.1…h.5` columns, then rescales by $1/10^4$ (returns were multiplied by 100
before fitting). This is exactly the recursion above, done internally by `arch`.

---

## 5. Asymmetric extensions

### 5.1 EGARCH (Nelson, 1991)

$$
\ln\sigma_t^2=\omega+\alpha\big(|z_{t-1}|-\mathbb E|z|\big)+\gamma z_{t-1}+\beta\ln\sigma_{t-1}^2,
\qquad z_{t-1}=\epsilon_{t-1}/\sigma_{t-1}.
$$

- Modelling $\ln\sigma^2$ guarantees positivity, so no inequality constraints are needed.
- $\gamma<0$ captures the leverage effect: a negative shock ($z_{t-1}<0$) raises log-variance.
- Multi-step analytic expectations are **not** available because of the exponential
  non-linearity. Hence `arch` uses simulation: 250 paths, averaged. That is why
  `GarchBaselineModel.predict` passes `method="simulation"` for EGARCH and why its numbers are
  non-deterministic (audit F4).

### 5.2 GJR-GARCH (Glosten–Jagannathan–Runkle, 1993)

$$
\sigma_t^2=\omega+\big(\alpha+\gamma\mathbf 1\{r_{t-1}<0\}\big)\epsilon_{t-1}^2+\beta\sigma_{t-1}^2 .
$$
Stays in the variance (positivity requires $\alpha+\gamma\ge0$), captures asymmetry linearly,
and *does* admit the analytic recursion of §4.3 with $\alpha\to\alpha+\gamma/2$ if you assume
symmetry of $z$.

Interpretation of $\gamma>0$: a negative shock adds $\gamma\epsilon^2$ of extra variance
compared with a positive shock of the same size. This is the standard specification for Indian
equities.

**In code**: `GJRGarchModel` (subclass of `GarchBaselineModel`, `o=1`). Tested in
`tests/test_baselines.py::test_gjr_garch_baseline` (asserts `gamma[1]` appears in parameters).
**Not used by any experiment** — a gap.

---

## 6. HAR-RV (Corsi, 2009)

Instead of modelling latent variance, model the *realised* variance directly with a
heterogeneous autoregression:

$$
RV^{(d)}_{t+1}=\beta_0+\beta_d RV^{(d)}_t+\beta_w RV^{(w)}_t+\beta_m RV^{(m)}_t+u_{t+1},
$$
where $RV^{(d)}_t$ is 1-day RV, $RV^{(w)}_t=\frac15\sum_{i=1}^{5}RV^{(d)}_{t-i+1}$,
$RV^{(m)}_t=\frac1{22}\sum_{i=1}^{22}RV^{(d)}_{t-i+1}$.

Economic story: three types of market participant — daily traders, weekly hedgers, monthly
institutions — produce a volatility cascade, so variance at three horizons predicts the next
day's. Empirically $\beta_d\approx0.35$, $\beta_w\approx0.45$, $\beta_m\approx0.25$, and
$R^2\approx0.6$–$0.75$ for daily equity index data. It is remarkably hard to beat, which is why
it is the benchmark (H2).

**Log version** (recommended, and the project's `mode="log"`):
$$
\ln RVOL_{t+1}=\beta_0+\beta_d\ln RVOL^{(d)}_t+\beta_w\ln RVOL^{(w)}_t+\beta_m\ln RVOL^{(m)}_t+u_{t+1}.
$$
The log stabilises the variance of the residuals across regimes and makes coefficients
comparable.

**This project's implementation deviates in three ways** (audit F15) — know them before quoting
coefficients:

| Textbook HAR | `har.py` |
|---|---|
| Uses high-frequency $RV$ | uses $r^2$ (noisy proxy) |
| Components are *averages of RV* | averages of $r^2$ — same in spirit |
| Target is $RV_{t+1}$ (1 day) | target is $\sum_{i=1}^{5}r^2_{t+i}$ (5 days) |
| Full windows only | `min_periods=1` → partial windows at series start |

Because the target is a 5-day *sum* while the regressors are *daily averages*, the intercept
absorbs a factor of ~5. The fitted $\beta$s are therefore not numerically comparable with
published HAR coefficients, though their relative sizes are informative.

---

## 7. Choosing the loss — and why QLIKE

We observe a proxy $y_t$ of latent variance $h_t^\star$ with $y_t=h_t^\star+\text{noise}$.
Patton (2011) asks: which loss $L(y,\hat h)$ produces a ranking of forecasts by $\mathbb E[L]$
that is the same as the ranking you would get with the *true* $h^\star$? Answer: only loss
functions of the form
$$
L(y,\hat h)=\big(y^{k}-\hat h^{k}\big)^{2}\ \text{family},\quad\text{specifically }
L(h^\star,\hat h)=\hat h-h^\star\ln\hat h \ \text{(QLIKE)}
$$
(up to affine transformations), i.e. the Bregman/robust family. MSE on the proxy does *not*
have this property — it lets a forecast win by fitting proxy noise.

QLIKE as implemented:
$$
\text{QLIKE}(y,\hat h)=\ln\hat h+\frac{y}{\hat h}.
$$
Properties: minimum at $\hat h=y$; penalises under-forecasting more than over-forecasting;
scale-invariant. MSE and MAE are still reported (`evaluate_forecasts`) because they are
interpretable in units practitioners care about — but **model selection is by QLIKE**.

---

## 8. Forecast aggregation over the target horizon

Four ways to turn a 1-day model into a 5-day forecast, in increasing correctness:

1. **Multiply by 5**: $\sum_{h=1}^5\hat\sigma^2_{t+h}\approx5\hat\sigma^2_{t+1}$ — assumes no
   mean reversion; biased whenever $\alpha+\beta<1$ (see §4.4).
2. **Analytic recursion** (§4.3): exact under GARCH — used for GARCH(1,1) and GJR.
3. **Simulation**: draw $z^{(s)}_{t+h}$, iterate the variance equation, average — used for
   EGARCH (250 paths).
4. **Direct multi-horizon modelling**: define the target as the 5-day sum and regress on it
   directly — used by HAR and every ML/deep model. Avoids aggregation error entirely, at the
   cost of an overlapping-target inference problem (MA(4) errors → DM with $q=4$).

The project uses (2)/(3) for GARCH-family models and (4) for everything else. That is a fair
comparison, but note it: the econometric models are *aggregated*, the ML models are *direct*.

---

## 9. Survey of alternatives you should know about (not implemented)

| Model | Idea | Why not here |
|---|---|---|
| EWMA / RiskMetrics | exponential weighting | implemented as a *feature*, not a model |
| GARCH-M | variance in the mean equation | needs a return-forecast target |
| FIGARCH | fractional integration | long memory already approximated by HAR |
| Stochastic volatility (SV) | $\ln\sigma_t^2$ follows its own AR(1) with its own shock | latent; needs MCMC or particle filter; the biggest missing piece for a research portfolio |
| Realised GARCH | measurement equation for RV + GARCH state | needs intraday RV |
| HEAVY | two-factor: return variance + RV | needs intraday RV |
| HAR-X | HAR + exogenous regressors | *is* what the ML models do implicitly |
| Neural GARCH | $\sigma_t^2$ from a small RNN | subsumed by `DeepVolatilityModel` |

---

## 10. Mapping: concept → code → output

| Concept | Implementation | Fitted on | Output location |
|---|---|---|---|
| GARCH(1,1) | `GarchBaselineModel(model_type="GARCH")` | `X_train["ret_lag0"]` | `runs/baselines_validation_preds.parquet` |
| EGARCH(1,1) | `GarchBaselineModel(model_type="EGARCH")`, 250 sims | same | same |
| GJR-GARCH | `GJRGarchModel` | same | not run |
| HAR-RV (variance) | `HarRvModel(mode="variance")` | returns + 5-day RV target | same |
| Log-HAR + smearing | `HarRvModel(mode="log")` | returns + log-RVOL target | same |
| Rolling vol, EWMA, semivar | `build_volatility_features` | — | `data/processed/*_features_raw.parquet` |
| RV target | `compute_realised_variance` | — | `data/processed/*_targets.parquet` |
| QLIKE | `compute_qlike` | — | `reports/tables/*.md` |

---

## 11. Exercises

1. **Derive** $\mathbb E_t[\sigma^2_{t+h}]$ from scratch, without looking at §4.3, and verify the
   worked example numbers.
2. **Fit** GARCH(1,1) with normal and Student-t errors on the training returns. Report
   $\hat\omega,\hat\alpha,\hat\beta$, the implied half-life, and the annualised long-run
   volatility. Compare with NIFTY 50's realised 2008–2019 volatility.
3. **Show** that naive ×5 aggregation overstates the 5-day sum when $\sigma^2_{t+1}>\bar\sigma^2$;
   quantify the gap for $\alpha+\beta=0.9$ and a shock of $3\bar\sigma^2$.
4. **Compare** HAR variance vs Log-HAR QLIKE on validation and explain the sign of the
   difference using the smearing factor.
5. **Compute** Parkinson and Garman–Klass 5-day variance for 100 dates and correlate with
   close-to-close RV. Which proxy has the higher correlation with the *next* week's
   close-to-close RV, and why is that not the same question as "which is a better estimator"?
6. **Implement** GJR-GARCH in the Phase 3 script and DM-test it against GARCH. (You will need to
   add it to the `models` dict in `run_baselines.py` — see
   [../implementation/06_BASELINE_MODELS.md](../implementation/06_BASELINE_MODELS.md) §8.)

---

## 12. Next

[06_ECONOMETRICS.md](06_ECONOMETRICS.md) — the inference machinery: ARMA, MLE, diagnostics,
and how to tell whether a fitted volatility model is adequate.
