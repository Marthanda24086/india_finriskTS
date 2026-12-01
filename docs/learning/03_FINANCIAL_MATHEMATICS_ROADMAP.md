# 03 — FINANCIAL MATHEMATICS ROADMAP

From "a return is a percentage" to "a conditional variance forecast with a calibrated interval",
in seven stages. Each stage is anchored to a file in this repository so the theory never floats
free of the code.

---

## Stage 1 — Returns and compounding

| | |
|---|---|
| Learn | simple vs log returns, additivity, why $\ln$ for multi-period aggregation, dividends/adjustment |
| Read | [../concepts/04_FINANCIAL_TIME_SERIES.md](../concepts/04_FINANCIAL_TIME_SERIES.md) §1–2 |
| Code | `features/returns.py::compute_log_returns` |
| Verify | `uv run pytest tests/test_returns.py -v` (additivity, constant price, non-positive guard) |
| Do | Take 10 real `^NSEI` closes and compute both return series; show the 10-day sums differ |
| Know you are done when | You can say why a 10-day log return is a sum but a 10-day simple return is a product |

---

## Stage 2 — Volatility as the object of interest

| | |
|---|---|
| Learn | why variance is forecast rather than price; volatility clustering; stylised facts (fat tails, leverage effect, mean reversion of vol) |
| Read | [../concepts/05_VOLATILITY_MODELLING.md](../concepts/05_VOLATILITY_MODELLING.md) §1–3 |
| Code | `features/volatility.py` (rolling vol, EWMA, semivariance) |
| Do | Plot rolling 21-day vol over 2008–2026 and mark the four big episodes (2008 GFC, 2013 taper, 2020 COVID, 2022 hikes). Explain why the level shifts |
| Know you are done when | You can explain why $\mathrm{Var}(r_t \mid \mathcal F_{t-1})$ is predictable while $r_t$ is not |

---

## Stage 3 — Realised variance

| | |
|---|---|
| Learn | $RV_{t,t+h}=\sum_{i=1}^{h} r_{t+i}^2$; why a sum of squares is an estimator of integrated variance; proxy noise and why it matters for the loss function |
| Read | [../concepts/05_VOLATILITY_MODELLING.md](../concepts/05_VOLATILITY_MODELLING.md) §4 |
| Code | `targets/realised_volatility.py::compute_future_sum`, `compute_realised_variance` |
| Verify | `tests/test_no_leakage.py::test_leakage_2_target_lookahead_isolation` |
| Do | Compute $RV_{t,t+5}$ by hand for one origin and match `target_rv_5d` to 10 decimals |
| Know you are done when | You can explain the direction of the bias when you use a noisier proxy, and why QLIKE survives it |

**The 5-day horizon is the project's core design choice.** It matches a trading week, it is long
enough for signal to dominate microstructure noise, and it makes every target overlap by 4 days —
which is the source of the HAC correction and half the inference difficulty.

---

## Stage 4 — Conditional variance models

| | |
|---|---|
| Learn | ARCH → GARCH(1,1) → EGARCH → GJR; persistence $\alpha+\beta$; the multi-step recursion; why EGARCH needs simulation |
| Read | [../concepts/05_VOLATILITY_MODELLING.md](../concepts/05_VOLATILITY_MODELLING.md) §5–7, [../concepts/06_ECONOMETRICS.md](../concepts/06_ECONOMETRICS.md) |
| Code | `models/garch.py` (`GarchBaselineModel`, `GJRGarchModel`) |
| Derive | $E_t[\sigma^2_{t+k}]$ for GARCH(1,1) and its $k\to\infty$ limit $\omega/(1-\alpha-\beta)$ |
| Do | Check the code's 5-day sum against your closed form to 8 decimals |
| Know you are done when | You can explain why a GARCH 5-day forecast is analytic but an EGARCH one is not |

---

## Stage 5 — HAR and the long-memory shortcut

| | |
|---|---|
| Learn | HAR as a parsimonious long-memory model; the day/week/month cascade; why RV averages beat daily squared returns; the *scale* trap |
| Read | [../concepts/05_VOLATILITY_MODELLING.md](../concepts/05_VOLATILITY_MODELLING.md) §8 |
| Code | `models/har.py::_extract_har_features` |
| Do | Reproduce Corsi's specification (averages of RV, `min_periods` = window) and compare QLIKE to the repo's version. Report the difference honestly — this is audit F15 |
| Know you are done when | You can explain why the repo's $\beta_d,\beta_w,\beta_m$ are **not** comparable to textbook values (target is a 5-day sum, predictors are daily means) |

---

## Stage 6 — Evaluation: QLIKE, not MSE

| | |
|---|---|
| Learn | why MSE is not robust to proxy noise (Patton 2011); QLIKE's form $\ln h + y/h$; the minimum at $h=y$; why rankings can flip when the proxy improves |
| Read | [../concepts/14_PROBABILISTIC_FORECASTING.md](../concepts/14_PROBABILISTIC_FORECASTING.md) §2, [../concepts/02_PROBABILITY_AND_STATISTICS.md](../concepts/02_PROBABILITY_AND_STATISTICS.md) |
| Code | `data/preprocessing.py::compute_qlike` |
| Verify | `tests/test_returns.py::test_qlike_minimum_at_truth`, `::test_qlike_asymmetry` |
| Do | Grid-search $h$ for a fixed $y$ and show the minimum at $h=y$; then plot QLIKE against $h/y$ |
| Know you are done when | You can explain why the reported QLIKE values are negative (the constant −1) and why that does not affect comparisons |

---

## Stage 7 — From point forecast to distribution

| | |
|---|---|
| Learn | quantiles, VaR, ES; conformal intervals and exchangeability; why a 5-day variance becomes a 1-day VaR by dividing by 5 |
| Read | [../concepts/15_CONFORMAL_PREDICTION.md](../concepts/15_CONFORMAL_PREDICTION.md), [../concepts/16_FINANCIAL_RISK_MEASUREMENT.md](../concepts/16_FINANCIAL_RISK_MEASUREMENT.md) |
| Code | `uncertainty/conformal.py`, `uncertainty/risk_metrics.py` |
| Verify | `tests/test_uncertainty.py` (18 tests) |
| Do | Recompute $LR_{POF}$ for the 99 % case by hand and match 7.091. Then explain why a *conservative* VaR is still a rejection |
| Know you are done when | You can explain the difference between "the model is wrong" and "the model over-reserves capital", and why H7 was rejected for the second reason |

---

## The financial argument in one page

1. Equity index returns are close to unpredictable in the mean but strongly predictable in the
   second moment.
2. The second moment is what risk management, option pricing and position sizing actually need.
3. Realised variance over the next 5 sessions is a clean, model-free target — and a *noisy proxy*
   for the latent variance, which constrains the choice of loss.
4. Conditional-variance models (GARCH family) parameterise the dynamics; HAR summarises long
   memory in three regressors; ML learns nonlinearities from 65 features; Transformers try to
   learn temporal structure from 30-day windows.
5. On ~2.9 k daily observations, the flexible models do not beat gradient boosting — a
   small-sample result, not a verdict on Transformers in general.
6. A point forecast is not a risk number. Intervals need coverage guarantees, and on
   heteroskedastic financial series only the *rolling* procedure comes close.
7. Tail risk is where all of this is weakest: Gaussian VaR fails its backtest, and ES is not even
   backtested in this repository.

## Next

[04_MACHINE_LEARNING_ROADMAP.md](04_MACHINE_LEARNING_ROADMAP.md) — the modelling side in depth.
