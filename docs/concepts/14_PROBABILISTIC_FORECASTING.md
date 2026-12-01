# 14 — PROBABILISTIC FORECASTING

> **Status in this project: 🟡 PARTIAL.** Conformal intervals exist
> (`uncertainty/conformal.py`). **Quantile regression, pinball loss, CRPS and any parametric
> predictive distribution do NOT exist** (audit F20). The deep models train with MSE and produce a
> point forecast; the only uncertainty the system can express is conformal.

---

## 1. Why a point forecast is not enough for risk

A 5-day volatility forecast of 18 % (annualised) answers a different question from "what is the
probability that 5-day realised variance exceeds the level implied by my VaR limit?" The second
needs the whole predictive distribution. Every risk number in [16](16_FINANCIAL_RISK_MEASUREMENT.md)
— VaR, ES, expected shortfall contribution, capital — is a functional of that distribution, not of
its mean.

Formally, a probabilistic forecast is a distribution $\hat F_{t+5}$ such that
$$
P\big(RV_{t,t+5}\le q \mid \mathcal F_t\big)=\hat F_{t+5}(q).
$$
A point forecast is $\hat F$ collapsed to one number, and collapsing discards exactly the
information a risk manager is paid to hold.

---

## 2. The objects

| Object | Definition | What it answers |
|---|---|---|
| Point forecast | $\hat y$ | "best guess" |
| Quantile forecast | $\hat q_\tau$, $P(y\le\hat q_\tau)=\tau$ | "worst case at level $\tau$" |
| Prediction interval | $[\hat q_{\alpha/2},\hat q_{1-\alpha/2}]$ | "range with $1-\alpha$ coverage" |
| Predictive distribution | $\hat F$ | everything |
| Density | $\hat f$ | tail shape, skew, kurtosis |

---

## 3. Quantile regression

Minimise the **pinball (check) loss**:
$$
\rho_\tau(u)=u\big(\tau-\mathbb 1\{u<0\}\big)=
\begin{cases}\tau u & u\ge0\\ (\tau-1)u & u<0\end{cases}
\qquad u=y-\hat q_\tau .
$$

Why it works: the expected loss $\mathbb E[\rho_\tau(y-q)]$ is minimised at the true $\tau$-quantile,
because its subgradient is $\tau-P(y<q)$, which is zero when $P(y<q)=\tau$.

**Worked example.** $y=0.004$, $\hat q_{0.9}=0.003$, $\tau=0.9$: $u=0.001>0$, loss
$=0.9\times0.001=0.0009$. If instead $\hat q_{0.9}=0.006$: $u=-0.002$, loss
$=(0.9-1)(-0.002)=0.0002$. Under-prediction is penalised 4.5× more than over-prediction at
$\tau=0.9$ — that asymmetry is the entire point.

Linear quantile regression: $\hat q_\tau(x)=x^\top\beta_\tau$, solved by linear programming
(`statsmodels.QuantReg`). Each $\tau$ is a separate fit, and nothing forces the fitted quantiles to
be monotone in $\tau$ (the "quantile crossing" problem) — you must post-sort them.

**In this project:** easy to add. `statsmodels.quantreg` is already a transitive dependency of
`statsmodels`, so no new package. Fit on log-RVOL with the same 65 features, at
$\tau\in\{0.05,0.1,\dots,0.95\}$, back-transform with $\exp(2\cdot)$.

---

## 4. Scoring rules

### 4.1 Pinball loss (per quantile)
$$
L_\tau=\frac1n\sum_i\rho_\tau\big(y_i-\hat q_{\tau,i}\big).
$$

### 4.2 CRPS — Continuous Ranked Probability Score
$$
\mathrm{CRPS}(\hat F,y)=\int_{-\infty}^{\infty}\big(\hat F(z)-\mathbb 1\{z\ge y\}\big)^2dz .
$$
It is a *strictly proper* score: it is minimised only by the true distribution, so it cannot be
gamed by a sharp-but-wrong forecast. For an ensemble of $M$ members,
$$
\mathrm{CRPS}=\frac1M\sum_{m}|x_m-y|-\frac{1}{2M^2}\sum_{m}\sum_{m'}|x_m-x_{m'}| .
$$

### 4.3 Interval score (Winkler)
For a central $(1-\alpha)$ interval $[l,u]$:
$$
S_\alpha(l,u;y)=(u-l)+\frac{2}{\alpha}(l-y)\mathbb 1\{y<l\}+\frac{2}{\alpha}(y-u)\mathbb 1\{y>u\}.
$$
This is the score to report if you want a single number that trades width against coverage — it
penalises wide intervals, which pure coverage does not.

### 4.4 Coverage
$$
\text{coverage}=\frac1n\sum_i\mathbb 1\{l_i\le y_i\le u_i\}.
$$

---

## 5. Calibration vs sharpness

These are the two axes and they conflict:

- **Calibration** (reliability): of all days you said "90 % interval", 90 % should be inside.
- **Sharpness** (informativeness): intervals should be narrow.

A trivial forecast — $[0,\infty)$ — is perfectly calibrated and useless. A forecast of $[\hat y,\hat y]$
is perfectly sharp and never covers. **Proper scoring rules force you to trade them correctly**;
reporting coverage alone allows the degenerate wide-interval solution.

The project's current reporting is coverage-only (audit F18). Adding the interval score (§4.3) would
take ~10 lines and would materially strengthen the H6 discussion — for example by showing that
rolling conformal achieves 90.1 % coverage at the cost of X % wider intervals than split conformal.

---

## 6. Reliability diagram and PIT

**PIT** (probability integral transform): $u_i=\hat F_i(y_i)$. If $\hat F$ is correct, $u_i\sim U(0,1)$
i.i.d. Plot the histogram: U-shaped ⇒ intervals too narrow (over-confident); hump-shaped ⇒ too wide;
skewed ⇒ biased.

The PIT histogram is the single best diagnostic for a probabilistic forecaster and it is not
implemented. It is ~15 lines given a parametric predictive distribution.

---

## 7. Where the project's intervals actually come from

`uncertainty/conformal.py` builds intervals empirically from residual quantiles of past forecasts —
distribution-free, no parametric assumption. That is a legitimate and modern route (see
[15](15_CONFORMAL_PREDICTION.md)); the gap is that **no parametric or quantile-regression baseline
is evaluated**, so there is no comparison that would tell you whether conformal's width is
competitive.

A minimal, high-value experiment (Priority 3):

| Interval method | Assumption | Implemented? |
|---|---|---|
| Split conformal | exchangeability | ✅ |
| Rolling conformal (W=252) | local exchangeability | ✅ |
| Quantile regression on log-RVOL | correct quantile model | ❌ |
| Gaussian on log-RVOL (analytic) | log-normal RV | ❌ |
| Student-t on log-RVOL | heavy tails | ❌ |
| Bootstrap of the model residual | i.i.d. residuals | ❌ |

Comparing all six on the same 1 187 test days, with coverage **and** interval score, is a
publishable table for an undergraduate thesis — and it directly repairs the H6 evidential gap.

---

## 8. A concrete worked example: Gaussian predictive interval

If $\ln\sqrt{RV}\sim N(\mu,\sigma^2)$, then $RV$ is log-normal: $\mathbb E[RV]=e^{2\mu+2\sigma^2}$
(note: that is the smearing factor, so the project's Duan correction is exactly this moment), and
the $\tau$-quantile of $RV$ is
$$
q_\tau=\exp\big(2\mu+2\sigma\Phi^{-1}(\tau)\big).
$$
With $\mu=\ln0.18=-1.715$, $\sigma=0.35$ (typical for 5-day log-RVOL):
$$
q_{0.05}=\exp(-3.43+2\times0.35\times(-1.645))=\exp(-4.58)=0.0103,
\quad
q_{0.95}=\exp(-3.43+1.151)=\exp(-2.279)=0.1024 .
$$
So a 90 % interval for 5-day realised variance is roughly $[0.010,\,0.102]$ — an order of magnitude
wide. That is not a defect of the method; it is the actual uncertainty of a 5-day variance forecast,
and it is why point-forecast QLIKE differences of 0.05 are small relative to the interval width.

---

## 9. Exercises

1. **Pinball by hand.** For $y=0.004$ and $\tau\in\{0.1,0.5,0.9\}$, compute $\rho_\tau$ at
   $\hat q=0.003$ and $0.006$. Tabulate. At which $\tau$ is the model's error worst?
2. **Subgradient proof.** Show that $\partial\mathbb E[\rho_\tau(y-q)]/\partial q=\tau-P(y<q)$ and
   hence the minimiser is the $\tau$-quantile.
3. **Quantile regression.** Fit `statsmodels.QuantReg` for 9 quantiles on log-RVOL, check for
   crossing, sort, back-transform, and compute coverage per quantile on validation. Compare with
   the conformal numbers in `reports/tables/phase7_conformal_coverage.md`.
4. **CRPS.** Implement the ensemble form of CRPS for the 9 quantiles (treat them as an ensemble) and
   report it for HAR-RV vs Random Forest. Which wins, and does it agree with QLIKE?
5. **Interval score.** Add Winkler's score to `run_uncertainty_experiments.py`. Show that rolling
   conformal's coverage gain costs width, and quantify it.

---

## 10. References

- Koenker, R. & Bassett, G. (1978). Regression Quantiles. *Econometrica* 46(1), 33–50.
- Koenker, R. (2005). *Quantile Regression*. Cambridge University Press.
- Gneiting, T. & Raftery, A. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation.
  *JASA* 102(477).
- Gneiting, T., Balabdaoui, F. & Raftery, A. (2007). Probabilistic Forecasts, Calibration and
  Sharpness. *JRSS-B* 69(2).
- Winkler, R. (1972). A Decision-Theoretic Approach to Interval Estimation. *JASA* 67(337).
- Dawid, A. P. (1984). Present Position and Potential Developments: Some Personal Views.
  Statistical Theory: The Prequential Approach. *JRSS-A* 147(2).

---

## 11. Next

[15_CONFORMAL_PREDICTION.md](15_CONFORMAL_PREDICTION.md) — the method the project actually uses,
with its guarantees *and* the reasons those guarantees do not hold here.
