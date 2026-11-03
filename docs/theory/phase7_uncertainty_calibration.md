# Phase 7: Uncertainty Calibration, Conformal Prediction, and VaR/ES Backtesting

> Rule R12: Mathematical notes precede every implementation.

---

## 1. Motivation

A point forecast of 5-day realised variance is not enough for risk management.
Traders and risk managers need **intervals** around the forecast and want
assurances that those intervals are *calibrated* — i.e., a "90 % prediction
interval" really does contain the true realised variance 90 % of the time.

They also translate variance forecasts into **Value-at-Risk (VaR)** and
**Expected Shortfall (ES)** to comply with Basel III / IV capital requirements.
Both claims (interval coverage, VaR/ES) need empirical backtests.

---

## 2. Conformal Prediction for Time Series

### 2.1 Fundamentals

Given a fitted model $\hat{f}$ and a significance level $\alpha \in (0,1)$,
conformal prediction constructs prediction intervals

$$C(X_{t+1}) = [\hat{f}(X_{t+1}) - q_{1-\alpha}, \;\; \hat{f}(X_{t+1}) + q_{1-\alpha}]$$

where $q_{1-\alpha}$ is a quantile of **nonconformity scores** computed on
a *held-out calibration set* that was **not used for training**.

The nonconformity score (residual on variance scale) is:

$$s_t = |Y_t - \hat{f}(X_t)|, \quad t \in \mathcal{D}_{\text{cal}}$$

The guarantee is:

$$\Pr(Y_{T+1} \in C(X_{T+1})) \geq 1 - \alpha$$

under *exchangeability* of the data — which does NOT hold for financial time
series (returns are heteroskedastic and serially dependent).

### 2.2 Validity under Non-Exchangeability

For non-exchangeable time series, two approaches restore approximate coverage:

**Split conformal** (Papadopoulos et al., 2002):
Use a fixed held-out calibration split. Coverage degrades gracefully with
mild serial correlation but fails badly during regime shifts (e.g., COVID).

**Adaptive Conformal Inference (ACI)** (Gibbs & Candes, 2021):
Update $\alpha_t$ adaptively based on past coverage errors:

$$\alpha_t = \alpha_{t-1} + \gamma \cdot (\alpha - \mathbf{1}\{Y_t \notin C_{t-1}\})$$

where $\gamma > 0$ is a step-size. ACI achieves **marginal long-run coverage**
even under distribution shift, at the cost of wider/narrower bands in different
regimes.

**Rolling calibration** (our approach):
Recalibrate the score quantile $q_{1-\alpha}$ using a rolling window of the
most recent $W$ nonconformity scores. This is a practical simplification of ACI.

### 2.3 Prediction Intervals on Variance Scale

Our models predict on the **log-volatility scale** $\ln(\text{RVOL})$, but
evaluation is on the **variance scale** $RV = \text{RVOL}^2$.

Steps to form an interval on the variance scale:
1. Compute model predictions $\hat{y}_t$ (log-RVOL) and calibration residuals
   $s_t = |y_t^{\text{true}} - \hat{y}_t|$ on calibration data.
2. Compute $q_{1-\alpha}$ as the $(1-\alpha)$-quantile of $\{s_t\}$.
3. Form log-RVOL interval: $[\hat{y}_{T+1} - q, \; \hat{y}_{T+1} + q]$.
4. Back-transform to variance:
   $[\exp(2(\hat{y}_{T+1} - q)), \; \exp(2(\hat{y}_{T+1} + q))]$.

We evaluate three coverage levels: $1-\alpha \in \{90\%, 95\%, 99\%\}$.

---

## 3. VaR and Expected Shortfall from Variance Forecasts

### 3.1 Definitions

Let $r_{t+1}$ denote the 1-day log-return of NIFTY 50 at time $t+1$.

**Value-at-Risk at level $p$**:

$$\text{VaR}_{t,p} = \mu_t + \sigma_t \cdot z_p$$

where $z_p$ is the $p$-th quantile of the assumed return distribution and
$\sigma_t = \sqrt{h_t / 5}$ annualised to 1-day using the 5-day forecast $h_t$.

**Expected Shortfall at level $p$**:

$$\text{ES}_{t,p} = \mu_t + \sigma_t \cdot \frac{\phi(z_p)}{p}$$

where $\phi$ is the standard normal pdf (assuming Gaussian returns).

For simplicity we assume $\mu_t = 0$ (zero-mean daily returns) — a standard
risk-management convention for short horizons.

### 3.2 VaR Backtests

**Kupiec's POF (Proportion of Failures) test** (Kupiec, 1995):

Let $T$ be the number of out-of-sample days, $x$ the number of VaR violations
(days when $r_{t+1} < -\text{VaR}_{t,p}$), and $\hat{p} = x/T$ the empirical
failure rate. Under H₀: $p_{\text{true}} = p$, the LR statistic

$$LR_{\text{POF}} = -2 \ln \frac{p^x (1-p)^{T-x}}{\hat{p}^x (1-\hat{p})^{T-x}} \sim \chi^2(1)$$

is asymptotically chi-squared with 1 degree of freedom.

**Christoffersen's Conditional Coverage (CC) test** (Christoffersen, 1998):

The POF test does not check *independence* of violations. The CC test jointly
checks:
1. **Unconditional coverage**: $\Pr(I_t = 1) = p$ (same as POF)
2. **Independence**: $\Pr(I_t = 1 | I_{t-1} = 1) = \Pr(I_t = 1 | I_{t-1} = 0)$

Let $n_{ij}$ be the count of transitions from state $i$ to state $j$
(where $I_t = \mathbf{1}\{r_{t+1} < -\text{VaR}_{t,p}\}$). Then:

$$LR_{\text{ind}} = -2 \ln \frac{\mathcal{L}(\hat{p})}{\mathcal{L}(\hat{\pi}_{00}, \hat{\pi}_{11})}$$

$$LR_{\text{CC}} = LR_{\text{POF}} + LR_{\text{ind}} \sim \chi^2(2)$$

where $\hat{\pi}_{ij} = n_{ij} / (n_{i0} + n_{i1})$.

H₆ and H₇ are confirmed if:
- H₆: Rolling conformal intervals achieve nominal coverage across regimes.
- H₇: VaR/ES pass Kupiec POF (p-value > 0.05) and Christoffersen CC (p-value > 0.05) at $p \in \{1\%, 5\%\}$.

---

## 4. Implementation Plan

```
src/indiafints/uncertainty/
├── __init__.py
├── conformal.py          # SplitConformalPredictor, RollingConformalPredictor
└── risk_metrics.py       # compute_var_es, kupiec_pof_test, christoffersen_cc_test

scripts/run_uncertainty_experiments.py
tests/test_uncertainty.py
reports/tables/phase7_conformal_coverage.md
reports/tables/phase7_risk_backtest.md
```

All conformal calibration uses the **validation period (2020–2021)** as the
calibration set and evaluates on the **test period (2022–2026)** — strictly
respecting Rule R5 (test set lock).
