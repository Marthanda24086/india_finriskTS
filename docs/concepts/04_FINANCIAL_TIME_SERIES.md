# 04 — FINANCIAL TIME SERIES

The statistical grammar of the project: how a return series behaves, what "stationary" means,
and which of its properties the models exploit.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $P_t$ | closing price level at day $t$ |
| $r_t$ | log return, $r_t=\ln(P_t/P_{t-1})$ |
| $\mathcal F_t$ | information set at the 15:30 IST close of day $t$ |
| $\sigma_t^2$ | conditional variance $\mathrm{Var}(r_t\mid\mathcal F_{t-1})$ |
| $RV_{t,t+h}$ | $h$-day realised variance $\sum_{i=1}^{h}r_{t+i}^2$ |
| $RVOL$ | $\sqrt{RV}$ |
| $y_t$ | modeling target $\tfrac12\ln RV_{t,t+5}$ |
| $w$ | rolling window length in trading days |

Convention: index $t$ is *always* the forecast origin, $t+i$ with $i\ge1$ is always future.

---

## 2. Simple vs log returns

$$
R_t=\frac{P_t-P_{t-1}}{P_{t-1}},\qquad
r_t=\ln\frac{P_t}{P_{t-1}}=\ln(1+R_t).
$$

**Derivation of additivity.** By telescoping:
$$
\sum_{t=1}^{T}r_t=\sum_{t=1}^{T}\big(\ln P_t-\ln P_{t-1}\big)=\ln P_T-\ln P_0 .
$$
Simple returns do not have this property: $\prod(1+R_t)=P_T/P_0$ multiplicatively.

**Why log returns dominate financial modelling:**

1. **Additivity over time** — a 5-day return is the sum of five 1-day returns, so variance
   aggregation is straightforward.
2. **Symmetry** — a $+10\%$ and a $-10\%$ log move sum to zero; simple returns do not
   ($1.1\times0.9=0.99$).
3. **Approximate normality at short horizons** — for small $R$, $r\approx R$.
4. **No lower bound problem on the downside** — $r\to-\infty$ maps to $P\to0$, whereas $R$ is
   bounded at $-100\%$.

**Costs**: log returns are not portfolio-additive (a weighted sum of log returns is not the
portfolio log return). For index-level work this does not matter.

In code: `data/preprocessing.py::compute_log_returns`, tested for additivity in
`tests/test_returns.py::test_log_returns_additivity`.

---

## 3. Stationarity

**Strict stationarity**: the joint distribution of $(X_{t_1},\dots,X_{t_k})$ equals that of
$(X_{t_1+h},\dots,X_{t_k+h})$ for all $h$ — the process's whole law is time-invariant.

**Weak (covariance) stationarity**: $\mathbb E[X_t]=\mu$, $\mathrm{Var}(X_t)=\sigma^2$, and
$\mathrm{Cov}(X_t,X_{t-k})=\gamma_k$ — all independent of $t$.

Why it matters: OLS, the sample ACF, and most asymptotic results are justified under weak
stationarity. Prices are *not* stationary (they trend); returns are approximately so; variance
is not (it clusters), which is exactly why GARCH exists — it models the *non-stationary second
moment* with a stationary recursion.

**Tests you can run** (none currently in the repo — a gap):
- **ADF**: $H_0$ = unit root (non-stationary).
- **KPSS**: $H_0$ = stationary. Use both; they have opposite nulls.
- **ARCH-LM**: $H_0$ = no conditional heteroskedasticity; rejecting is the *justification* for
  GARCH.

```python
# statsmodels recipe for your own notebook (not currently in the repo)
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import het_arch
print(adfuller(returns.dropna()))     # p < 0.05 -> reject unit root
print(kpss(returns.dropna()))         # p > 0.05 -> cannot reject stationarity
print(het_arch(returns.dropna()))     # p < 0.05 -> ARCH effects present
```

---

## 4. Trend, seasonality, and what this project ignores

| Component | Present in Indian equities? | Handled here? |
|---|---|---|
| Long-run trend | yes (drift ≈ 10–12 % p.a.) | ignored — the target is variance, not level |
| Day-of-week effect | weak/decayed post-2000 | ignored |
| Month-of-year (Budget, expiry week) | yes, mild | ignored — a research gap |
| Earnings season clustering | yes | ignored |
| Expiry-day effects (last Thursday/weekly) | yes for volatility | ignored — a real gap for a 5-day target |

Ignoring seasonality is defensible for a 5-day variance target (it averages over a week) but
means a residual seasonal component sits in the error term. Adding weekday and
days-to-expiry dummies is a cheap upgrade.

---

## 5. Autocorrelation and partial autocorrelation

$$
\rho_k=\frac{\gamma_k}{\gamma_0},\qquad \gamma_k=\mathrm{Cov}(X_t,X_{t-k}).
$$

**Sample ACF**: $\hat\rho_k=\frac{\sum_{t=k+1}^{T}(x_t-\bar x)(x_{t-k}-\bar x)}{\sum_t(x_t-\bar x)^2}$,
with a $\pm1.96/\sqrt T$ band under white noise.

**PACF** $\phi_{kk}$: the correlation at lag $k$ after removing the linear effect of lags
$1..k-1$. Reading rule: AR($p$) → ACF decays, PACF cuts off after $p$; MA($q$) → the reverse;
ARMA → both decay.

**What you actually see in this data** (`reports/figures/nifty50_acf_stylised_facts.png`):

| Series | ACF pattern |
|---|---|
| $r_t$ | essentially zero at all lags — no linear predictability |
| $r_t^2$ | significant and slowly decaying for 40+ lags |
| $\lvert r_t\rvert$ | even more persistent than $r_t^2$ |

This is the empirical foundation of the whole project: **mean is unpredictable, variance is
predictable**.

---

## 6. White noise and the random walk

**White noise**: $\mathbb E[\epsilon_t]=0$, $\mathrm{Var}=\sigma^2$, $\mathrm{Cov}(\epsilon_t,\epsilon_s)=0$.
If additionally iid, it is *strict* white noise. Note: white noise does not require normality.

**Random walk**: $P_t=P_{t-1}+\epsilon_t$, so $r_t=\epsilon_t$. Then
$\mathrm{Var}(P_t\mid P_0)=t\sigma^2$ — the variance grows linearly with horizon, and the
process is non-stationary. The best forecast of $P_{t+h}$ is $P_t$; *volatility* still scales
as $\sqrt h$.

**Practical consequence:** "the price is a random walk" is *not* the same as "the variance is
constant". GARCH models a random walk in the mean with a time-varying variance, which is a much
better description of equity indices.

---

## 7. Rolling windows and exponential weighting

**Rolling (equal-weight) variance** over $w$ days:
$$
\hat\sigma^2_{t}(w)=\frac{1}{w-1}\sum_{i=0}^{w-1}(r_{t-i}-\bar r_w)^2 .
$$
Properties: a shock enters at full weight and leaves abruptly after $w$ days; effective sample
size $= w$; lag $=(w-1)/2$.

**EWMA (RiskMetrics)**:
$$
\hat\sigma_t^2=(1-\lambda)r_{t-1}^2+\lambda\hat\sigma_{t-1}^2,\qquad \lambda\approx0.94 \text{ daily}.
$$
Properties: geometric decay with half-life $=\ln(0.5)/\ln\lambda \approx 11$ days at
$\lambda=0.94$; smooth; never forgets entirely.

Relationship: EWMA is an exponentially weighted average of past squared returns; GARCH(1,1) is
EWMA plus mean reversion to a long-run level. That single sentence is the whole difference
between `vol_ewma_20d` and a GARCH forecast.

**In code:** `features/volatility.py` builds rolling std for windows {5,10,20,30,60}, `ewm(span=s)`
for spans {10,20,60} (note: pandas `span` ↔ $\lambda=1-2/(\text{span}+1)$, so span 20 ↔ λ≈0.905),
and `vol_past_rv_{w}d` as the rolling sum of squares.

**Worked example.** $r_{t-1}^2=4\times10^{-4}$, $\hat\sigma_{t-1}^2=2\times10^{-4}$, $\lambda=0.94$:
$\hat\sigma_t^2=0.06\cdot4\times10^{-4}+0.94\cdot2\times10^{-4}=2.12\times10^{-4}$, i.e. daily
vol 1.456 % → annualised 23.1 %.

---

## 8. Volatility clustering, long memory, fat tails

**Clustering**: large changes follow large changes. Diagnostic: ACF of $r^2$ decays slowly and
significantly. Model: GARCH / HAR / stochastic volatility.

**Long memory**: $\rho_k(r^2)\approx ck^{2d-1}$ with $0<d<0.5$ ("fractional integration"). HAR's
three horizons (1, 5, 22 days) are a parsimonious approximation to a long-memory cascade.

**Fat tails**: excess kurtosis of NIFTY 50 daily returns is roughly 5–10. Sources: volatility
mixture (normal conditional on $\sigma_t$, fat unconditionally), jumps, and news clustering.
Consequence: Gaussian prediction intervals under-cover — the motivation for H6.

**Serial dependence in higher moments**: third and fourth moments also cluster. The leverage
effect is a third-moment phenomenon: $\mathrm{Corr}(r_t, \sigma_{t+1})<0$.

---

## 9. Structural breaks and non-stationarity

A **structural break** is a change in the data-generating parameters. In Indian equities:
1991 liberalisation, 2003–07 boom, 2008 GFC, 2013 taper tantrum, 2016 demonetisation,
2020 COVID, 2022 rate hikes, 2023–26 rally.

Why it matters here: **the model is fitted on 2008–2019 and applied to 2022–2026.** If the
unconditional variance level shifted down (it did), a static fit will over-forecast variance —
which is precisely the observed VaR behaviour (20 breaches where 59 were expected). This is not
a bug in the code; it is a *finding about the experiment design*, and the reason walk-forward
refitting is the top reliability upgrade.

Detection methods (not implemented, concepts in
[13_CHANGE_POINT_DETECTION.md](13_CHANGE_POINT_DETECTION.md)): CUSUM on squared returns, Chow
test at known dates, Bai–Perron for unknown dates, Bayesian online change-point detection.

---

## 10. The five stylised facts, and where each is used

| Fact | Empirical signature | Project use |
|---|---|---|
| Absence of return autocorrelation | ACF($r$) ≈ 0 | why the target is variance, not price |
| Volatility clustering | ACF($r^2$) ≫ 0 | GARCH, HAR, `vol_*` features |
| Fat tails | kurtosis ≫ 3 | Student-t GARCH, conformal intervals |
| Leverage effect | $\mathrm{Corr}(r_t,\sigma_{t+1})<0$ | `vol_downside_semivar_*`, EGARCH, GJR-GARCH |
| Long memory | slow hyperbolic ACF decay | HAR (1/5/22-day components) |

---

## 11. Exercises

1. Reproduce the ACF figure from the cached data and report the lag at which ACF($r^2$) first
   becomes insignificant. Compare with ACF($|r|$).
2. Fit EWMA with $\lambda\in\{0.90,0.94,0.97\}$; plot all three against realised 5-day
   volatility. Which reacts fastest, and why is that not automatically best?
3. Verify that `vol_past_rv_5d` equals the sum of the last five squared returns, by direct
   computation, for one date.
4. Run ADF and KPSS on NIFTY 50 log returns and on NIFTY 50 log prices. Report both p-values
   and interpret the combination.
5. Construct a synthetic series with a variance break at $t=500$ and show that a rolling 60-day
   volatility estimate takes ~30 days to adapt. Quantify the lag.

---

## 12. Next

[05_VOLATILITY_MODELLING.md](05_VOLATILITY_MODELLING.md) turns these facts into models.
