# 08 — SELF-ASSESSMENT

Questions grouped by level, with answers. Cover the answer, answer aloud, then check. If you can
answer levels 1–2 without notes, you can defend this project in an interview or a seminar. Level 3
is where research begins.

---

## Level 1 — orientation

**1. What does this project forecast?**
Five-day cumulative realised variance, $RV_{t,t+5}=\sum_{i=1}^{5}r_{t+i}^2$, from information
available at the 15:30 IST close of day $t$. Reported volatility is $\sqrt{RV}$.

**2. What are the three splits, with dates and row counts?**
Train 2008-03-28→2019-12-31, 2 869 rows. Validation 2020-01-01→2021-12-31, 498. Test
2022-01-03→2026-10-23, 1 187 (frozen).

**3. How many features, in which groups?**
65: 25 returns, 25 volatility, 15 cross-asset. Each has an `available_at` of `t_close_1530_IST`.

**4. Why is the primary loss QLIKE and not MSE?**
The target is a noisy proxy for latent variance. QLIKE is robust to proxy noise — it ranks models
consistently regardless of which unbiased proxy you use (Patton 2011). MSE is not, so an MSE
ranking can flip when the proxy improves.

**5. Which model has the best validation QLIKE?**
Random Forest, −6.3134, with LightGBM second at −6.2932. HAR-RV is −6.2139.

**6. Why is the best model not used in `predict_live.py`?**
It uses HAR-RV. That is a limitation: the CLI predates the Phase 4 ranking and was never updated.

**7. What does `make dashboard` do today?**
Fails. `streamlit` is not installed or declared, and `dashboard/app.py` has three `KeyError`s on
first render (F1).

---

## Level 2 — mechanism

**8. Why is $\ln(P_t/P_{t-1})$ preferred to the simple return for this target?**
Log returns are additive over time, so a multi-day return is a sum and a multi-day variance is a
sum of squares with clean algebra. Simple returns aggregate multiplicatively.

**9. Where exactly could leakage enter, and which test catches it?**
Features (rolling/shifts), targets (future returns), scaling (val/test in the scaler), and split
boundaries. Tests 1–5 in `test_no_leakage.py`. Note that **none** of the five catches F2, the
5-row boundary label crossing — that is a genuine gap.

**10. Why does the DM test use Newey–West with lag 4?**
Targets overlap by 5 days, so loss differentials are autocorrelated up to lag 4. HAC standard
errors at $q=h-1$ keep the test from over-rejecting.

**11. Why can a tree not extrapolate, and why does that matter for 2022–2026?**
A tree predicts the mean of the leaf containing the input; outside the training range it returns
the boundary leaf's mean. If 2022–2026 volatility sits above the 2008–2019 range, tree forecasts
are biased low.

**12. Why was the LSTM slower on the GPU than the CPU?**
The workload is tiny: 2 869 × 30 × 12 ≈ 1.03 M input scalars, batch 32. Kernel launch and
synchronisation overhead exceeds the arithmetic saved. Measured 0.91× (i.e. 10 % slower).

**13. What is the difference between split and rolling conformal?**
Split calibrates once on a fixed validation set; rolling recomputes the quantile from a 252-day
buffer that ingests realised outcomes as they arrive. Rolling adapts to heteroskedasticity; split
does not, which is why split under-covers at 90 % (86.2 %) and rolling does not (90.1 %).

**14. Is conformal coverage *guaranteed* here?**
No. The finite-sample guarantee requires exchangeability; a rolling window on a heteroskedastic
series is not exchangeable. Coverage measured here is empirical and can drift.

**15. Why does an excess of *fewer* VaR violations still reject the model?**
Kupiec's POF is two-sided: it tests whether the violation rate equals nominal. Over-reserving
capital is a misspecification, just a safer one.

**16. What is the root cause of the VaR over-conservatism?**
Gaussian zero-mean VaR with $\sigma^2_{daily}=RV_{5d}/5$, fitted on a training period containing
2008, applied to a structurally lower-volatility 2022–2026 sample. Predicted variance is too high,
so bands are too wide.

---

## Level 3 — judgement

**17. H3 says sequence models do not beat gradient boosting. What is the correct scope of that
claim?**
It is about ~2.9 k daily observations with 12 variates and a 5-day horizon. It says nothing about
intraday data, large panels, or pretrained models. PatchTST p = 0.0108 and iTransformer p = 0.0281
are evidence that *these* implementations were worse, in *this* sample.

**18. Is H5 actually supported?**
Not as tested. `rho = +0.385, p = 0.217` is a *non-significant* rank correlation being read as
support for rank change — with 12 models the test has almost no power, and the 0.90 threshold is
arbitrary (F8). A per-regime DM test or a permutation null on rank inversion is the defensible
design.

**19. Name three places a reported number is currently not trustworthy.**
(a) GARCH forecasts: missing rows silently median-filled (F5). (b) Deep models: first 29 rows are
padded with a repeated median, ~6 % of the 498 validation rows (F7). (c) EGARCH: unseeded
simulation, so the number changes between runs (F4). Plus the 5-row boundary leak (F2) and the
redefined H4 (F3).

**20. What would you fix first, and why?**
F2 and F3: one is a data-integrity defect at the test lock, the other is a false claim about a
pre-registered hypothesis. Both are cheap. F1 is visible, so fix it the same week.

**21. How would you get a confidence interval for "RF beats HAR"?**
Stationary block bootstrap over the daily QLIKE differential (block 10–20 days, to respect
overlap and volatility clustering), percentile CI, then compare with the DM p-value. If they
disagree, investigate the HAC lag.

**22. Why are 7 hypotheses and 12 models a problem?**
At α = 0.05 with dozens of pairwise tests, expect false positives. Without Benjamini–Hochberg or a
pre-registered primary endpoint, "p = 0.0082 confirms H1" overstates the evidence.

**23. What is the honest status of H4?**
Not tested. No foundation-model code exists. `reports/FINAL_REPORT.md` redefined H4 as "domain
realism" (F3); the pre-registered H4 was about Chronos/TimesFM/Moirai.

**24. What does this project genuinely establish?**
A leak-free, chronologically split Indian equity panel (2008–2026) with 65 causal features; a
consistent evaluation of econometric, linear, tree and sequence models on one frozen window with a
proxy-robust loss and HAC-corrected tests; evidence that at this sample size gradient boosting
beats sequence Transformers; a working rolling-conformal procedure within ~1 pp of nominal; and a
measured hardware profile (8-thread CPU policy, 10.66× PatchTST GPU speedup).

**25. What does it not establish?**
Foundation-model performance, latent-regime structure, ES adequacy, intraday realised variance,
or anything about live trading.

---

## Scoring

| Score | Interpretation |
|---|---|
| 1–7 correct | you can operate the repo |
| 8–16 | you understand the method |
| 17–25 | you can supervise this work |
| 25 and you disagree with some answers | good — check them against the code and the audit |

Disagreement is the point. Every answer above is traceable to a file, a test or a saved table; if
you think one is wrong, the repository is the arbiter, not this document.
