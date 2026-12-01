# 12 — FINANCIAL RISK PIPELINE

> **Status: 🟡 Partial.** `src/indiafints/uncertainty/risk_metrics.py` —
> `compute_var_es`, `compute_violations`, `kupiec_pof_test`, `christoffersen_cc_test`. All four run and
> are tested. ES is computed but **never backtested**; no portfolio or volatility-targeting code
> exists (audit F17, F20).

---

## 1. Results (test, 1 187 days)

| Model | Level | N | Violations | Empirical | Nominal | LR_POF | p_POF | LR_CC | p_CC | Reject? |
|---|---|---|---|---|---|---|---|---|---|---|
| HAR-RV | 95 % | 1 187 | 20 | 1.685 % | 5.000 % | 36.549 | 0.0000 | 37.235 | 0.0000 | **YES** |
| HAR-RV | 99 % | 1 187 | 4 | 0.337 % | 1.000 % | 7.091 | 0.0077 | 7.118 | 0.0285 | **YES** |

**H7 verdict: partially rejected — in the conservative direction.** Too *few* breaches means the VaR
bands are too wide, i.e. capital is over-reserved. Regulators prefer that failure mode; it is still a
failure.

**Root cause, stated in the report:** HAR-RV was fitted on 2008–2019 including the GFC; 2022–2026 is
structurally calmer, so $\hat{RV}$ is biased high and the VaR band is correspondingly wide.

---

## 2. `compute_var_es`

Assumption set, which must be stated every time these numbers are quoted:

1. **Zero mean.** No drift adjustment.
2. **Gaussian.** $z_{0.95}=1.6449$, $z_{0.99}=2.3263$.
3. **Daily horizon derived from a 5-day forecast:** $\hat\sigma^2_{\text{daily}}=\hat{RV}_{t,t+5}/5$.
4. **Overlapping windows** are treated as independent.

$$
\widehat{\mathrm{VaR}}_\alpha=z_{1-\alpha}\,\hat\sigma_{\text{daily}},\qquad
\widehat{\mathrm{ES}}_\alpha=\hat\sigma_{\text{daily}}\frac{\phi(z_{1-\alpha})}{\alpha}.
$$

Sign convention: losses reported as positive numbers.

**Three defects in the assumption set** (audit F17):

- **Fat tails ignored.** Real Indian index returns have kurtosis around 8–12; Gaussian VaR at 99 %
  under-states a Student-t tail by roughly 20–30 %.
- **Overlap ignored.** $\hat\sigma^2=\hat{RV}/5$ is the correct *average* daily variance over the next
  5 days, but a 1-day VaR wants today's conditional variance. Using the average smooths the forecast
  and widens it in calm days, which contributes to the over-coverage.
- **Horizon mixing.** A 5-day variance forecast divided by 5 is not a 1-day variance forecast, and the
  report does not say which of the two the VaR represents.

---

## 3. `kupiec_pof_test` — unconditional coverage

$$
LR_{POF}=-2\ln\frac{\alpha^{x}(1-\alpha)^{n-x}}{\hat\pi^{x}(1-\hat\pi)^{n-x}}\sim\chi^2_1,\qquad
\hat\pi=x/n.
$$

Verified by hand in [../concepts/16](../concepts/16_FINANCIAL_RISK_MEASUREMENT.md) §4.1: with
$n=1187$, $x=20$, $\alpha=0.05$ the statistic is 36.50, matching the reported 36.549.

**Interpretation trap:** POF is two-sided by construction. A rejection can mean *too many* breaches
(dangerous) or *too few* (conservative). The report correctly identifies which, but the test statistic
itself does not — so always report the empirical rate alongside the p-value.

---

## 4. `christoffersen_cc_test` — independence and joint

$$
LR_{IND}=-2\ln\frac{(1-\hat\pi)^{n_{00}+n_{10}}\hat\pi^{n_{01}+n_{11}}}
{(1-\hat\pi_0)^{n_{00}}\hat\pi_0^{n_{01}}(1-\hat\pi_1)^{n_{10}}\hat\pi_1^{n_{11}}}\sim\chi^2_1,\qquad
LR_{CC}=LR_{POF}+LR_{IND}\sim\chi^2_2.
$$

**Design problem specific to this project:** with a 5-day overlapping target evaluated at every daily
origin, the breach indicator $I_t$ is autocorrelated *by construction*, so $LR_{IND}$ will reject even
for a correctly specified model. The 95 % result (37.235, $p<0.0001$) is therefore not evidence against
the model — it is evidence that the test is being applied at the wrong sampling frequency.

**Fix (P1, ~15 lines):** run the backtest on every 5th day (non-overlapping origins) and report both
numbers. If $LR_{IND}$ survives that, the model genuinely clusters breaches.

---

## 5. `compute_violations`

```python
violations = (losses > var)   # boolean series
```

Simple and correct. It is consumed by both tests. It assumes losses and VaR share a sign convention —
worth an assertion, because a sign flip silently produces zero violations.

---

## 6. What is missing

| Item | Why it matters | Priority |
|---|---|---|
| **Acerbi–Szekely ES backtest** | H7's falsification names ES; nothing tests it | **P1** |
| **Filtered historical simulation** | removes the Gaussian assumption with data already in hand | P1 |
| **Non-overlapping backtest** | makes $LR_{IND}$ interpretable | **P1** |
| Student-t / empirical quantiles | tail shape | P2 |
| **Volatility targeting** | turns forecast accuracy into a decision-theoretic result | P3 (highest research value) |
| Portfolio / risk budgeting | out of scope for a single-asset study | P3 |
| Per-period recalibration of the Duan factor | addresses the H7 bias directly | P2 |

### 6.1 Volatility targeting — the experiment worth doing

```python
w_t = min(1.0, sigma_star / sigma_hat_annualised_t)
r_port_t = w_{t-5} * r_t                      # 5-day forecast → position held 5 days
```

Compare constant-weight vs targeted on 2022–2026: annualised return, volatility, Sharpe, max drawdown.
This converts a 0.05 QLIKE difference into "the portfolio's Sharpe rose from X to Y", which is what
persuades a reader. ~60 lines, data already present, no new dependency.

---

## 7. Live path — `scripts/predict_live.py`

```
python scripts/predict_live.py --origin 2026-10-23
```

Outputs: HAR-RV point forecast, three conformal bands, 1-day VaR/ES, regime label. Re-trains HAR on
every call (~0.1 s — acceptable). Uses hardcoded regime thresholds (audit F6).

---

## 8. Exercises

1. **Hand-check the 99 % statistic.** Compute $LR_{POF}$ for $x=4$, $n=1187$, $\alpha=0.01$ and compare
   with 7.091.
2. **ES closed form.** Derive $\mathrm{ES}_\alpha=\sigma\phi(z_{1-\alpha})/\alpha$ and confirm
   $\mathrm{ES}_{95\%}/\mathrm{VaR}_{95\%}=1.253$.
3. **Non-overlapping.** Subsample every 5th test day, rerun both tests, and report $LR_{IND}$ before and
   after. Does the independence rejection survive?
4. **FHS.** Standardise test returns by $\hat\sigma_{daily}$, take the empirical 5 % quantile of the
   standardised residuals, rebuild VaR, and rerun Kupiec. Does over-coverage persist?
5. **Vol targeting.** Implement §6.1 and report the four performance statistics for both strategies.
   This is the exercise most likely to become a paper section.

---

## 9. Next

[13_EVALUATION_AND_BACKTESTING.md](13_EVALUATION_AND_BACKTESTING.md) — QLIKE, the DM test, and what
they can and cannot establish.
