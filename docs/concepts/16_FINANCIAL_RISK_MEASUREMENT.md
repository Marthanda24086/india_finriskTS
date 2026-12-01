# 16 — FINANCIAL RISK MEASUREMENT

> **Status in this project: 🟡 PARTIAL.** `uncertainty/risk_metrics.py` implements Gaussian
> zero-mean VaR/ES plus Kupiec POF and Christoffersen CC backtests, and they run
> (`reports/tables/phase7_risk_backtest.md`). Not implemented: ES backtesting (Acerbi–Szekely),
> filtered historical simulation, volatility targeting, portfolio construction (audit F20).

---

## 1. Volatility is not risk, but it is most of risk

Under a zero-mean model, $\mathrm{VaR}_\alpha=\sigma z_{1-\alpha}$ — risk is a *scaling* of
volatility. That is why volatility forecasting is the central task. But the scaling hides three
assumptions that this project's own H7 result exposes: zero mean, Gaussian tail, and a conversion
from a 5-day variance to a 1-day horizon.

---

## 2. Value at Risk

$$
\mathrm{VaR}_\alpha=-q_\alpha(R)\quad\text{(positive number for a loss)},
$$
where $q_\alpha$ is the $\alpha$-quantile of the return distribution. Meaning: "with probability
$1-\alpha$ the loss will not exceed VaR".

### 2.1 Three estimation routes

| Method | Formula | Assumption |
|---|---|---|
| **Parametric (Gaussian)** | $\mathrm{VaR}_\alpha=\sigma z_{1-\alpha}$ | normal returns — the project's route |
| **Historical simulation** | $\mathrm{VaR}_\alpha=-\text{empirical quantile of past returns}$ | the past is representative |
| **Filtered historical simulation (FHS)** | standardise past returns by $\hat\sigma_t$, take the quantile of standardised returns, rescale by $\hat\sigma_{t+1}$ | conditional shape is stable, level is not |

FHS is the standard industry compromise and is *easy* here because the project already has
$\hat\sigma_t$ for every day. It would fix the fat-tail problem without a new dependency.
**Not implemented** — and it is the cheapest meaningful upgrade in the risk module.

### 2.2 Numbers from this project

$RV_{t,t+5}$ is a **5-day** sum of squared returns, so
$$
\hat\sigma^2_{\text{daily}}=\widehat{RV}_{t,t+5}/5,\qquad
\widehat{\mathrm{VaR}}_{95\%}=1.6449\,\hat\sigma_{\text{daily}} .
$$

On 1 187 test days the Gaussian rule produced **20 breaches at 95 %** (1.685 % vs 5 % nominal) and
**4 at 99 %** (0.337 % vs 1 %). Both reject in Kupiec's POF test ($p<0.0001$ and $p=0.0077$).

**Diagnosis matters more than the verdict.** The model is not under-estimating risk; it is
over-estimating it, because HAR-RV was fitted on 2008–2019 (including the GFC) and the 2022–2026
period has structurally lower variance. From a regulatory standpoint that is the benign failure
mode; from a capital-efficiency standpoint it is still wrong, and it is exactly the change-point
story of [13](13_CHANGE_POINT_DETECTION.md).

---

## 3. Expected Shortfall

$$
\mathrm{ES}_\alpha=\mathbb E\big[-R \mid -R\ge \mathrm{VaR}_\alpha\big]
=\frac{1}{\alpha}\int_0^{\alpha}\mathrm{VaR}_u\,du .
$$

For a zero-mean Gaussian, in closed form:
$$
\mathrm{ES}_\alpha=\sigma\,\frac{\phi(z_{1-\alpha})}{1-\alpha}\quad(\text{per unit }\sigma).
$$
For $\alpha=0.05$: $\phi(1.6449)=0.1031$, so $\mathrm{ES}_{95\%}=0.1085\,\sigma$ — 8.5 % larger than
$\mathrm{VaR}_{95\%}$'s $0.1645\sigma$… no: the correct comparison is
$\mathrm{ES}/\mathrm{VaR}=0.1085/0.1645=0.66$? That is wrong, and it is worth catching the error
because it is a common one. Let us redo it.

The loss side is the *left* tail: $\mathrm{VaR}_\alpha=\sigma z_{1-\alpha}$ with $z_{1-\alpha}>0$,
and
$$
\mathrm{ES}_\alpha=\sigma\frac{\phi(z_{1-\alpha})}{\alpha}\quad\textbf{— divided by }\alpha,\ \text{not }1-\alpha .
$$
Then $\mathrm{ES}_{95\%}=\sigma\times0.1031/0.05=2.062\sigma$, which exceeds
$\mathrm{VaR}_{95\%}=1.645\sigma$ by 25 %. That is the correct relationship: ES ≥ VaR always, and the
ratio grows as $\alpha$ shrinks. At $\alpha=1\%$: $\phi(2.326)=0.0267$, so
$\mathrm{ES}=\sigma\times0.0267/0.01=2.67\sigma$ vs $\mathrm{VaR}=2.33\sigma$ — 15 % larger.

**ES is the coherent risk measure** (subadditive, monotone, positively homogeneous, translation
invariant); VaR is not subadditive and can penalise diversification. That is why Basel moved to
ES at 97.5 % for internal models.

---

## 4. Backtesting

A breach indicator: $I_t=\mathbb 1\{L_t>\mathrm{VaR}_{\alpha,t}\}$. Under a correct model,
$I_t\sim\text{Bernoulli}(\alpha)$ independently. Both parts are testable.

### 4.1 Kupiec POF (unconditional coverage)
$$
LR_{POF}=-2\ln\frac{\alpha^{x}(1-\alpha)^{n-x}}{\hat\pi^{x}(1-\hat\pi)^{n-x}}
\ \sim\ \chi^2_1,\qquad \hat\pi=x/n .
$$

**Worked check** with the project's 95 % result: $n=1187$, $x=20$, $\alpha=0.05$.
$\hat\pi=0.016849$. Numerator log: $\ln(0.05^{20}0.95^{1167})$.
$\ln$ numerator $=20\ln0.05+1167\ln0.95=20(-2.9957)+1167(-0.05129)=-59.914-59.856=-119.770$.
$\ln$ denominator $=20\ln0.016849+1167\ln0.983151=20(-4.0845)+1167(-0.016992)=-81.690-19.830=-101.520$.
$LR=-2(-119.770+101.520)=36.50$ — matches the reported 36.549. Reject at $\chi^2_1$.

### 4.2 Christoffersen CC (independence + joint)
Count transitions $n_{00},n_{01},n_{10},n_{11}$ between breach states:
$$
LR_{IND}=-2\ln\frac{(1-\hat\pi)^{n_{00}+n_{10}}\hat\pi^{n_{01}+n_{11}}}
{(1-\hat\pi_0)^{n_{00}}\hat\pi_0^{n_{01}}(1-\hat\pi_1)^{n_{10}}\hat\pi_1^{n_{11}}}
\sim\chi^2_1,
$$
with $\hat\pi_{0}=\frac{n_{01}}{n_{00}+n_{01}}$, $\hat\pi_{1}=\frac{n_{11}}{n_{10}+n_{11}}$, and
$LR_{CC}=LR_{POF}+LR_{IND}\sim\chi^2_2$.

Breaches cluster in crises; independence is usually the binding failure for a Gaussian model, and it
is why the project reports $LR_{CC}$ (37.235 at 95 %).

### 4.3 ES backtesting (Acerbi–Szekely)
$$
Z_1=\sum_t\frac{L_t\,\mathbb 1\{L_t\ge \mathrm{VaR}_{\alpha,t}\}}{n\,\alpha\,\mathrm{ES}_{\alpha,t}}\ \overset{?}{\in}\ (0,1)\ \text{under the model},
$$
with a second statistic $Z_2$ testing the tail jointly. **Not implemented**, although H7's
falsification condition mentions ES. This is a genuine hole: the project claims to test ES and does
not.

---

## 5. Multi-step VaR and the overlap trap

The project converts a 5-day variance forecast into a 1-day VaR via $\sigma^2_{daily}=RV/5$. That
implies, under independent and identically distributed daily returns, a 5-day variance of $5\sigma^2$
— i.e. the forecast of $RV_{t,t+5}$ is used to construct the *daily* number. Two issues:

1. **Overlapping windows.** A 5-day forecast at every daily origin overlaps its neighbours by 4 days
   in the target. The breach series $I_t$ is therefore autocorrelated *by construction*, which
   inflates $LR_{IND}$ even if the model is right. This is a real defect of the test design, not the
   model, and it is not disclosed.
2. **Horizon mismatch.** If you want a 5-day VaR, use $\mathrm{VaR}^{(5)}=z\sqrt{RV}$; if you want
   daily, use $\hat\sigma^2_{daily}$. Mixing them (as here) is defensible only if stated.

**Recommended:** report both a daily VaR from $\hat\sigma_{daily}$ and a 5-day VaR from $\hat{RV}$,
and run the backtest with a 5-day non-overlapping sampling (every 5th day) to remove the induced
dependence. That is a ~20-line change in `run_uncertainty_experiments.py`.

---

## 6. Volatility targeting (not implemented)

A vol-targeted position scales exposure inversely with forecast volatility:
$$
w_t=\frac{\sigma^\star}{\hat\sigma_{t,t+5}},
$$
with $\sigma^\star$ a target (e.g. 10 % annualised). Properties: reduces tail risk, improves Sharpe
for many assets, and — critically for research — gives a **decision-theoretic** evaluation of a
volatility forecast, which is far more persuasive than a QLIKE difference of 0.05.

This is arguably the single most valuable missing experiment: take the validation-selected model's
forecasts and show that a vol-targeted NIFTY position has better realised Sharpe / lower max
drawdown than a constant-weight position. Data is already present; the pipeline is ~60 lines.
It is Priority 3 in the upgrade roadmap and it would transform the project's empirical contribution.

---

## 7. Mapping to code

| Concept | Symbol | File |
|---|---|---|
| Gaussian VaR/ES | `compute_var_es` | `uncertainty/risk_metrics.py` |
| Breach indicators | `compute_violations` | same |
| Kupiec POF | `kupiec_pof_test` | same |
| Christoffersen CC | `christoffersen_cc_test` | same |
| End-to-end driver | `scripts/run_uncertainty_experiments.py` | scripts |
| Live single-origin risk | `scripts/predict_live.py` | scripts |

---

## 8. Exercises

1. **Redo the algebra.** Recompute $LR_{POF}$ for the 99 % case ($x=4$, $n=1187$, $\alpha=0.01$) and
   check it against the reported 7.091.
2. **ES closed form.** Derive $\mathrm{ES}_\alpha=\sigma\phi(z_{1-\alpha})/\alpha$ from
   $\mathrm{ES}=\frac1\alpha\int_0^\alpha\sigma z_{1-u}du$ using $z_{1-u}=\Phi^{-1}(1-u)$.
3. **FHS.** Standardise 2020–2021 and 2022–2026 returns by the HAR-RV daily $\hat\sigma_t$, pool the
   standardised residuals, and take their empirical 5 % quantile. Rebuild VaR and rerun Kupiec. Does
   over-coverage persist?
4. **Non-overlapping backtest.** Sample every 5th test day and rerun both tests. Report $LR_{IND}$
   before and after. Does the independence rejection survive?
5. **Vol targeting.** Build $w_t=\min(1,\,0.10/\hat\sigma^{\text{ann}}_{t,t+5})$ on NIFTY, compute
   annualised return, volatility, Sharpe and max drawdown for a constant-weight and a targeted
   strategy over 2022–2026. Report both.

---

## 9. References

- Jorion, P. (2006). *Value at Risk: The New Benchmark for Managing Financial Risk*, 3rd ed.
  McGraw-Hill.
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models.
  *Journal of Derivatives* 3(2).
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review* 39(4).
- Acerbi, C. & Szekely, B. (2014). Backtesting Expected Shortfall. *Risk* (Dec).
- Acerbi, C. & Tasche, D. (2002). On the Coherence of Expected Shortfall. *Journal of Banking &
  Finance* 26(7).
- Barndorff-Nielsen, O. & Shephard, N. (2002). Econometric Analysis of Realized Volatility and its
  Use in Estimating Stochastic Volatility Models. *JRSS-B* 64(2).
- Patton, A. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies.
  *Journal of Econometrics* 160(1).

---

## 10. Next

[17_HARDWARE_ACCELERATION.md](17_HARDWARE_ACCELERATION.md) — the last concept file: how the CPU,
GPU and NPU actually execute this workload.
