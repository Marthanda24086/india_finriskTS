# 15 — CONFORMAL PREDICTION

> **Status in this project: ✅ IMPLEMENTED** — `src/indiafints/uncertainty/conformal.py`
> (`SplitConformalPredictor`, `RollingConformalPredictor`, `coverage_by_regime`). It is the
> project's second-strongest implemented component after the leakage-safe data pipeline.
> Not implemented: ACI (adaptive conformal inference), Mondrian/regime-conditional conformal,
> and the coverage *guarantee* is over-claimed in prose (audit F18).

---

## 1. The idea

You have a model. You want an interval with a stated coverage probability, without assuming the
model is correct or the noise Gaussian. Conformal prediction does this using only **exchangeability**
and the model's own past errors.

Algorithm (split conformal):

1. Split your data into **fit** and **calibration** sets.
2. Fit $\hat f$ on fit.
3. Compute nonconformity scores on calibration: $s_i=|y_i-\hat f(x_i)|$.
4. Let $q=$ the $\lceil (n+1)(1-\alpha)\rceil/n$ empirical quantile of $\{s_i\}$.
5. Emit $C(x)=[\hat f(x)-q,\ \hat f(x)+q]$.

That is the whole method. Four lines of NumPy.

---

## 2. The coverage theorem, precisely

If $(X_1,Y_1),\dots,(X_{n+1},Y_{n+1})$ are exchangeable, then for the interval built from the first
$n$ and applied to the $(n+1)$-th,
$$
P\big(Y_{n+1}\in C(X_{n+1})\big)\ \ge\ 1-\alpha .
$$
The bound is **marginal** (averaged over the test point) and **distribution-free** (no assumption on
$P$ or on $\hat f$). Under continuity of the score distribution it is also $\le 1-\alpha+1/(n+1)$,
i.e. essentially exact.

Three things the theorem does **not** say:

1. It does not say coverage holds *conditionally* — e.g. within the turbulent regime.
2. It does not say the interval is sharp.
3. It does not survive non-exchangeability.

---

## 3. Why exchangeability fails for financial time series

Exchangeability means the joint distribution is invariant to permutation. A time series violates it
in at least four ways:

| Violation | Consequence here |
|---|---|
| **Serial dependence** | scores are autocorrelated; effective $n$ is far smaller than nominal $n$ |
| **Heteroskedasticity** | the score distribution in a calm month is nothing like a crisis month |
| **Overlapping targets** | $RV_{t,t+5}$ and $RV_{t+1,t+6}$ share 4 of 5 returns — scores are ~5-fold dependent |
| **Regime shift** | the 2022–2026 level differs from the 2020–2021 calibration level |

So the correct statement about this project is: **the finite-sample guarantee is not applicable, and
the 90.1 %/95.0 %/99.4 % figures are empirical observations, not guarantees.** The theme notes and
`FINAL_REPORT.md` both blur this (audit F18). That must be fixed in prose before anything is
submitted or published.

Note the direction: with overlapping targets and a *persistent* score process, marginal coverage can
still look fine while every conditional slice is wrong. That is exactly what a per-regime coverage
table is for, and the project does report one.

---

## 4. What the project's two predictors do

### 4.1 `SplitConformalPredictor`
Fit on train, calibrate on validation (or on an early part of it), emit fixed-width intervals on
test. Width does not adapt to conditions. Simple, and the honest baseline.

### 4.2 `RollingConformalPredictor` (window $W=252$)
At each test origin $t$, recompute the quantile from the last $W$ realised **scores** — i.e. from
pairs $(\hat y_{s}, y_s)$ for $s<t$. This is a legitimate **online** procedure: it uses only
information available before $t$. Two consequences:

- It adapts to volatility level, which is why coverage is better: 90.1 % vs 86.2 %.
- Because it ingests outcomes as they arrive, it is NOT the split-conformal theorem applied
  repeatedly. Its behaviour is analysed by Gibbs & Candès (2021) as an online algorithm whose
  coverage tracks the target under drift — with assumptions (bounded scores, learning rate) the
  project does not check.

Intervals are built on the **log-RVOL scale** and back-transformed, which is correct: the log scale
is closer to symmetric, so a symmetric conformal band there is asymmetric (and more sensible) on the
variance scale.

### 4.3 Measured result

| Nominal | Split | Rolling | Calm | Normal | Turbulent |
|---|---|---|---|---|---|
| 90 % | 86.2 % | **90.1 %** | 89.4 % | 92.2 % | 90.7 % |
| 95 % | 92.2 % | **95.0 %** | 95.0 % | 95.5 % | 93.8 % |
| 99 % | 98.9 % | **99.4 %** | 99.8 % | 98.5 % | 99.0 % |

Source: `reports/tables/phase7_conformal_coverage.md`, 1 187 test days, frozen 2022–2026.

Read it carefully: split conformal under-covers at 90 % by 3.8 pp; rolling fixes it. The 95 % split
number (92.2 %) is also 2.8 pp short. The project's own pass tolerance is ±5 pp, and 3.8 pp is
inside it — but `DECISIONS.md` D20 calls "systematically degraded" a failure. That inconsistency is
audit F18.

---

## 5. Adaptive conformal inference (ACI)

Gibbs & Candès (2021) update the miscoverage level online:
$$
\alpha_{t+1}=\alpha_t+\gamma\big(\alpha-\mathbb 1\{y_t\notin C_t\}\big),
$$
with learning rate $\gamma$. If the interval misses, $\alpha_t$ decreases (widen); if it covers,
$\alpha_t$ increases (narrow). The long-run average coverage converges to $1-\alpha$ **without**
exchangeability, for any bounded score sequence — a genuine online guarantee.

Default $\gamma$: they suggest values around 0.005–0.05; larger adapts faster and is noisier. At
$\gamma=0.01$, a persistent 10 % miscoverage corrects in ~10 days.

**Cost to implement:** ~15 lines inside `RollingConformalPredictor`. **This is the highest
value-per-line upgrade in the uncertainty module** and it is Priority 3.

---

## 6. Regime-conditional (Mondrian) conformal

Instead of one quantile over all scores, compute one per group:
$$
q^{(k)}=\text{Quantile}_{1-\alpha}\big(\{s_i: g_i=k\}\big),
$$
where $g_i$ is the regime label at $i$. This gives coverage *within* each regime — a much stronger
claim, and one a risk desk actually wants.

The price: smaller calibration sets (211 turbulent days in validation, so at $\alpha=0.05$ the
$q$ estimate is noisy), and the group label must itself be known at prediction time (which the
project's ex-ante VIX classifier satisfies — it uses only lagged/training information).

`coverage_by_regime()` already computes per-regime coverage, so the evaluation plumbing exists; only
the per-group quantile is missing.

---

## 7. Common mistakes

- **Using test labels to calibrate and then calling the result a guarantee.** Rolling conformal
  legitimately uses past test outcomes, but that makes it an online algorithm, not a
  held-out guarantee. Say which one you are claiming.
- **Symmetric intervals on a skewed scale.** Fixed here by working in log space.
- **Ignoring dependence when computing effective $n$.** With a 252-day window and 5-day overlapping
  targets there are ~50 effectively independent observations, so the $\pm 1/(n+1)$ term is ~2 pp,
  not 0.4 pp.
- **Reporting coverage without width.** Add the interval score ([14](14_PROBABILISTIC_FORECASTING.md) §4.3).
- **Assuming conformal fixes a biased point forecast.** It does not: it centres the interval on
  $\hat f$ and inherits its bias.

---

## 8. Exercises

1. **Hand computation.** With 9 calibration scores $\{1,2,3,4,5,6,7,8,9\}$, $\alpha=0.1$,
   compute $\lceil(10)(0.9)\rceil/9$ and the resulting $q$. What coverage do you expect on a 10th
   point?
2. **Verify non-adaptivity.** Run split conformal on test and plot interval width against India VIX.
   It should be flat. Then do the same for rolling. Quantify the width–VIX correlation for both.
3. **Effective sample size.** Compute the autocorrelation of the score series at lags 1–10 and
   estimate $n_{\text{eff}}=n/(1+2\sum_k\rho_k)$. How much smaller than $n$ is it?
4. **ACI.** Add the $\alpha$-update with $\gamma=0.01$ to `RollingConformalPredictor`; verify
   coverage at 90 % on test and plot $\alpha_t$ over time. Does it react around a volatility jump?
5. **Mondrian.** Implement per-regime quantiles and report per-regime coverage at 90 %. Compare the
   width against the global rolling band in the turbulent regime.

---

## 9. References

- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Papadopoulos, H., Proedrou, K., Vovk, V. & Gammerman, A. (2002). Inductive Confidence Machines for
  Regression. ECML.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. & Wasserman, L. (2018). Distribution-Free
  Predictive Inference for Regression. *JASA* 113(523).
- Angelopoulos, A. & Bates, S. (2023). Conformal Prediction: A Gentle Introduction.
  *Foundations and Trends in ML* 16(4). arXiv:2107.07511.
- Barber, R., Candès, E., Ramdas, A. & Tibshirani, R. (2023). Conformal Prediction Beyond
  Exchangeability. *Annals of Statistics* 51(2).
- Gibbs, I. & Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS.
  arXiv:2106.00170.
- Stankeviciute, K., Alaa, A. & van der Schaar, M. (2021). Conformal Time-Series Forecasting.
  NeurIPS. arXiv:2211.11957.

---

## 10. Next

[16_FINANCIAL_RISK_MEASUREMENT.md](16_FINANCIAL_RISK_MEASUREMENT.md) — turning a volatility
forecast into VaR, ES, and a backtest that can fail.
