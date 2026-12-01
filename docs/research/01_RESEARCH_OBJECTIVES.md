# 01 — RESEARCH OBJECTIVES

> Every claim in this file is checked against what the code does. Where a hypothesis was
> pre-registered but never tested, that is stated (see [00_PROJECT_AUDIT](../00_PROJECT_AUDIT.md) F3).

---

## 1. The central research problem

> **Can cheap, causally-constructed cross-asset information and modern sequence architectures improve
> five-day-ahead realised-variance forecasts for the Indian equity market, and can the resulting
> forecast uncertainty be calibrated well enough to support a risk decision?**

Restated as three sub-problems, because the sentence hides three different questions:

| Sub-problem | Question | Answered by |
|---|---|---|
| **Accuracy** | Does more information (cross-asset) or more flexibility (ML/DL) beat a 3-term HAR? | H1, H2, H3 |
| **Conditionality** | Does the ranking depend on the market regime? | H5 |
| **Uncertainty** | Can we attach intervals with the coverage we claim? | H6, H7 |

---

## 2. Why this target, not price

Forecasting $P_{t+5}$ is close to hopeless: the best available forecast of a price is essentially
today's price (a random walk), and the predictable component is tiny relative to the noise. Volatility
is different:

1. **It is persistent.** $r_t^2$ is autocorrelated for weeks; $P_t$ is not. That is why HAR-RV with
   three regressors achieves $R^2\approx0.5$ where a price model achieves $\approx0$.
2. **It is the input to every risk number.** VaR, ES, position sizing and capital all scale with
   $\sigma$, not with $\mu$.
3. **It is measurable ex post.** $RV_{t,t+5}=\sum r^2$ gives a target you can score against, which makes
   the exercise falsifiable rather than narrative.

That third point is why this project can claim results at all: with a price target you cannot
distinguish skill from luck at this sample size; with a variance target and a proxy-robust loss you can.

---

## 3. Variables

| Role | Variable | Construction | File |
|---|---|---|---|
| **Target** | $RV_{t,t+5}=\sum_{i=1}^{5}r_{t+i}^2$ | close-to-close log returns | `targets/realised_volatility.py` |
| Modelling target | $\ln RVOL=\tfrac12\ln RV$ | for ML/DL training | same |
| Evaluation scale | variance | QLIKE | `models/evaluation.py` |
| **Primary predictors** | 65 features in 3 groups | see [03_FEATURE_ENGINEERING](../implementation/03_FEATURE_ENGINEERING.md) | `features/*` |
| Return block | 25 | lags, squares, abs, signs, cumulative | `features/returns.py` |
| Volatility block | 25 | rolling sd/RV, EWMA, semivar, vol-of-vol, drawdown, Parkinson | `features/volatility.py` |
| Cross-asset block | 15 | Bank NIFTY corr/cov/beta, India VIX level/diffs/VRP/ratio | `features/cross_asset.py` |
| **Instruments** | NIFTY 50 (`^NSEI`), NIFTY Bank (`^NSEBANK`), India VIX (`^INDIAVIX`) | Yahoo Finance | `data/providers.py` |
| Horizon | $h=5$ trading days | | `configs/split.yaml` |

---

## 4. Baselines and challengers

| Tier | Models | Status |
|---|---|---|
| **Econometric baseline** | HAR-RV (variance), Log-HAR (smearing), GARCH(1,1)-t, EGARCH(1,1)-t | ✅ all run |
| Econometric, implemented but unused | GJR-GARCH(1,1,1) | ⚠️ exists, never in a results table |
| **Feature-based ML** | Ridge, Lasso, ElasticNet, Random Forest, LightGBM | ✅ all run |
| **Deep sequence** | LSTM(2×48), PatchTST(impl.), iTransformer(impl.) | ✅ all run |
| **Uncertainty** | Split conformal, rolling conformal (W=252) | ✅ both run |
| **Risk** | Gaussian VaR/ES, Kupiec POF, Christoffersen CC | ✅ all run |
| **Foundation models** | Chronos-2, TimesFM, Moirai | 📋 **not implemented** |

Twelve models are compared in Phase 6, which is the number that matters for the multiple-comparison
discussion.

---

## 5. The seven hypotheses — status as of 4 November 2026

| ID | Statement (abbreviated) | Pre-registered in `docs/hypotheses.md` | Tested? | Reported verdict | Honest verdict |
|---|---|---|---|---|---|
| **H1** | Cross-asset features improve forecasts | yes | ✅ | CONFIRMED (p=0.0082) | **Supported** for LightGBM on validation; attribution between bank and VIX channels unresolved |
| **H2** | ML beats econometric baselines | yes | ✅ | CONFIRMED (RF p=0.0020) | **Supported** |
| **H3** | Deep sequence models beat gradient boosting | yes | ✅ | CONFIRMED (did *not* beat) | **Supported**, with the caveat that PatchTST is not the paper's architecture |
| **H4** | Time-series foundation models improve generalisation | yes | ❌ **no code exists** | "CONFIRMED (Domain Realism)" | **NOT TESTED — the reported verdict is a post-hoc reformulation** |
| **H5** | Rankings change across regimes | yes | ✅ | CONFIRMED (ρ=0.385, p=0.217) | **Not established** — a non-significant correlation is not evidence of difference |
| **H6** | Conformal intervals maintain coverage | yes | ✅ | SUPPORTED | **Empirical observation**, not a guarantee (exchangeability violated) |
| **H7** | VaR/ES satisfy Kupiec and Christoffersen | yes | ✅ (ES not backtested) | PARTIALLY REJECTED | **Rejected**, conservative direction; ES untested |

Full hypothesis-by-hypothesis structure (null, alternative, metric, confounders):
[02_RESEARCH_HYPOTHESES.md](02_RESEARCH_HYPOTHESES.md).

---

## 6. Evaluation metrics and why each is there

| Metric | Formula | Purpose |
|---|---|---|
| **QLIKE** | $\ln\hat h+y/\hat h$ | primary; Patton-robust under noisy proxies |
| MSE (variance) | $(\hat h-y)^2$ | secondary; sensitive to the tail |
| MAE / RMSE (vol) | on $\sqrt{RV}$ | the scale a practitioner reads |
| MAE / RMSE (% ann) | $\times\sqrt{252/5}\times100$ | interpretable |
| `floored_count` | count of predictions at the 1e-8 floor | numerical-health diagnostic |
| **Diebold–Mariano** | HAC $t$-test on loss differential | pairwise significance |
| Coverage | empirical hit rate | interval validity |
| Kupiec POF / Christoffersen CC | LR tests | VaR validity |

Absent: block-bootstrap CIs, Model Confidence Set, SPA, interval score, CRPS, ES backtest.
See [07_STATISTICAL_INFERENCE.md](07_STATISTICAL_INFERENCE.md).

---

## 7. What the project can and cannot claim

**Can claim (verified, executed):**
1. A leak-free chronological panel 2008–2026 with 65 causal features, verified by five adversarial tests
   (one boundary-label exception, audit F2).
2. Shallow tree ensembles significantly outperform HAR-RV and GARCH(1,1) on 498 validation days under
   QLIKE with HAC-corrected DM tests.
3. At ~2.9 k training windows, this patch-Transformer implementation is significantly *worse* than
   LightGBM (p=0.0108), consistent with the small-sample regime.
4. Rolling conformal intervals achieve 90.1/95.0/99.4 % empirical coverage on 1 187 out-of-sample days.
5. A measured heterogeneous-hardware profile: 8-thread policy (2.85×), 10.66× PatchTST speedup, and a
   DirectML path that is numerically exact but slower than the CPU EP.

**Cannot claim:**
1. Anything about foundation models (H4).
2. That regimes change model rankings (H5 not demonstrated).
3. That conformal coverage is guaranteed.
4. That ES is adequate (never backtested).
5. That the models work on a genuinely frozen future — the test window ends 2026-10-23 and the project
   ran in November 2026, so "out-of-sample" means *unused in model selection*, not *unseen at design
   time*.

That last point deserves emphasis: it is normal practice, but the distinction between "held out" and
"collected after the fact" should be stated in any write-up.

---

## 8. Research questions, ordered by tractability

| # | Question | Cost | Value |
|---|---|---|---|
| Q1 | Does the VIX/VRP block alone recover H1's gain? | 1 hour | **high** — settles attribution |
| Q2 | Does a channel-independent PatchTST change H3? | 3 hours | **high** — the current test is of the wrong model |
| Q3 | Does ACI improve coverage under drift? | 2 hours | high |
| Q4 | Does volatility targeting improve Sharpe? | 1 day | **very high** — decision-theoretic evidence |
| Q5 | Does walk-forward retraining change the ranking? | 1 day | medium |
| Q6 | Do HMM filtered probabilities improve forecasts? | 3 days | medium |
| Q7 | Does a foundation model beat LightGBM? | 2 days + downloads | medium (likely negative) |
| Q8 | Does change-point-triggered recalibration fix H7? | 3 days | high (novel-enough) |

---

## 9. Deliverables a reader should expect

1. A reproducible pipeline (given the data) with 68 passing tests.
2. One results table per model family on one frozen validation window.
3. One uncertainty table with per-regime coverage.
4. One risk backtest, honestly rejected.
5. A hardware profile with measured speedups **and** measured non-speedups.

What is *not* delivered: a foundation-model comparison, a portfolio experiment, a change-point study.
Those are the three things to build next, in that order of tractability except where §8 says otherwise.

---

## 10. Next

[02_RESEARCH_HYPOTHESES.md](02_RESEARCH_HYPOTHESES.md) — each hypothesis written as a testable design.
