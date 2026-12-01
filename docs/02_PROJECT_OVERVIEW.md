# 02 — PROJECT OVERVIEW

## 1. Motivation

Indian equity index options price a forward-looking variance (India VIX). Whoever can forecast
the *realised* variance that will actually accrue over the next week has three advantages:

1. **Risk**: they can size positions, set margin buffers and compute VaR from a forecast rather
   than from a backward-looking window.
2. **Pricing**: the gap between implied (VIX) and expected realised variance is the variance risk
   premium — the core of volatility-selling strategies.
3. **Research**: Indian index volatility is under-studied relative to US/European markets,
   despite NSE being one of the largest derivatives exchanges by contract count.

The project's contribution is not a new model. It is a **carefully controlled comparison**:
everything is evaluated on one frozen out-of-sample window with one proxy-robust loss and one
HAC-corrected test, so the ranking is meaningful.

## 2. Objectives

| # | Objective | Evidence in repo | Status |
|---|---|---|---|
| O1 | Build a reproducible daily Indian equity panel 2008–2026 with provenance | `data/raw/manifest.json`, `providers.py` | ✅ |
| O2 | Construct a causal 5-day realised-variance target and prove no leakage | `targets/realised_volatility.py`, `tests/test_no_leakage.py` | ✅ (boundary caveat, F2) |
| O3 | Establish econometric baselines on identical splits | `models/har.py`, `models/garch.py` | ✅ |
| O4 | Test whether cross-asset features add value | `run_ml_experiments.py` (H1 ablation) | ✅ |
| O5 | Test whether ML beats econometrics | same (H2), DM test | ✅ |
| O6 | Test whether sequence Transformers beat boosting at this sample size | `run_deep_experiments.py` (H3) | ✅ |
| O7 | Test whether rankings change across regimes | `regimes/` (H5) | 🟡 (weak test, F8) |
| O8 | Produce calibrated prediction intervals without distributional assumptions | `uncertainty/conformal.py` (H6) | ✅ (empirical) |
| O9 | Backtest VaR/ES | `uncertainty/risk_metrics.py` (H7) | 🟡 (VaR yes, ES no) |
| O10 | Use the laptop's heterogeneous silicon well | `hardware/`, `scripts/benchmark_*.py` | 🟡 (NPU unverified, F14) |
| O11 | Test foundation models | — | 📋 absent (F3/F20) |

## 3. Central research question

> Under a strictly frozen post-2021 test period and a proxy-robust loss, does adding Indian
> cross-asset information and nonlinear model capacity improve 5-day realised-volatility
> forecasts beyond a HAR-RV baseline, and are the resulting uncertainty and risk statements
> calibrated?

Three things make this question answerable rather than rhetorical:

- **One loss.** QLIKE is the unique loss (up to affine transformation) that ranks forecasts
  consistently when the target is an imperfect proxy for latent variance (Patton, 2011). Using
  MSE would let a model win by fitting proxy noise.
- **One test.** Overlapping 5-day targets induce MA(4) errors in the loss differential; the DM
  test uses a Bartlett kernel with `q = 4`. A naive paired t-test would over-reject.
- **One frozen window.** 2022-01-03 → 2026-10-23 was never used for fitting, tuning or
  selection in Phases 3–6. (Caveat: H6/H7 thresholds were chosen with validation results in
  hand — disclose this.)

## 4. Secondary questions

| ID | Question | Test | Reported answer |
|---|---|---|---|
| SQ1 | Does Bank NIFTY + India VIX information help? | H1 ablation, DM | yes, p = 0.0082 on validation |
| SQ2 | Do tree ensembles beat HAR/GARCH? | H2, DM | yes, RF p = 0.0020 |
| SQ3 | Do LSTM/PatchTST/iTransformer beat LightGBM? | H3, DM | no; LSTM ties (p = 0.579), Transformers significantly worse |
| SQ4 | Do model rankings depend on the regime? | H5, Spearman of ranks | ρ = 0.385 but p = 0.217 — evidence is weak (F8) |
| SQ5 | Do conformal intervals keep nominal coverage after 2022? | H6, empirical coverage | rolling: 90.1 / 95.0 / 99.4 % |
| SQ6 | Does Gaussian VaR built on these forecasts pass backtests? | H7, Kupiec + Christoffersen | no, but on the conservative side |
| SQ7 | Do foundation models help? | H4 | **not tested** |

## 5. The forecasting target

$$
RV_{t,t+5} \;=\; \sum_{i=1}^{5} r_{t+i}^{2},
\qquad
r_{t+i} \;=\; \ln\!\frac{P_{t+i}}{P_{t+i-1}},
\qquad
RVOL_{t,t+5} \;=\; \sqrt{RV_{t,t+5}} .
$$

- **Forecast origin** $t$: NSE close, 15:30 IST. Every feature is computable from data with
  timestamp ≤ that close.
- **Horizon**: 5 trading days (one trading week).
- **Modeling scale**: $y_t = \ln RVOL_{t,t+5} = \tfrac12 \ln RV_{t,t+5}$, because variance is
  positive and right-skewed; training on the log keeps gradient magnitudes comparable in calm
  and crisis periods.
- **Evaluation scale**: variance (QLIKE, MSE) and volatility (MAE, RMSE), annualised as
  $RVOL \cdot \sqrt{252/5} \cdot 100$.
- **Back-transformation**: $\widehat{RV} = e^{2\hat y}\,\overline{e^{2e}}$ (Duan's smearing),
  not $e^{2\hat y}$, because $\mathbb{E}[e^{2y}] \ge e^{2\mathbb{E}[y]}$.

Why five days and not one? A one-day variance target is dominated by microstructure noise
(close-to-close squared returns have a signal-to-noise ratio near 0.1). Aggregating five days
raises the signal, and five days is a natural risk-reporting and rebalancing horizon. The cost
is overlapping targets, which forces HAC inference.

## 6. Instruments and why each one

| Instrument | Yahoo ticker | Role | Information content |
|---|---|---|---|
| NIFTY 50 | `^NSEI` | target | the 50 largest liquid NSE stocks; the benchmark everyone hedges |
| NIFTY Bank | `^NSEBANK` | covariate | financials ≈ 35 % of NIFTY 50 weight; banks are the transmission channel for Indian credit and rate shocks, so they often move first |
| India VIX | `^INDIAVIX` | covariate | NSE's model-free implied volatility from NIFTY options; a *forward-looking* variance expectation, and the source of the variance risk premium |

Cross-asset rationale: if bank stress leads index stress, then `bank_ret`, the 20/60-day
target–bank correlation and beta carry information not present in NIFTY's own past. If option
markets price variance efficiently, VIX and the VRP (`VIX − 20d realised`) add a second,
option-implied view. The H1 ablation is exactly a test of these two claims.

Details: [concepts/03_FINANCIAL_MARKETS.md](concepts/03_FINANCIAL_MARKETS.md).

## 7. Data sources

| Source | Access | Licence / status | Notes |
|---|---|---|---|
| Yahoo Finance via `yfinance` | `YahooProvider` | Apache-2.0 client; data under Yahoo ToS; **unofficial** | `describe()` reports `is_official: False`. Adequate for research; not for production valuation. |
| NSE India historical CSV | `CsvImportProvider` | exchange terms apply | implemented, tested, **never used by a pipeline** |

No scraping (R9). Raw files are immutable, SHA-256 hashed into `manifest.json`. See
[operations/03_DATASET_REFERENCE.md](operations/03_DATASET_REFERENCE.md).

## 8. Model families compared

| Family | Models | Why included |
|---|---|---|
| Econometric | HAR-RV (variance), Log-HAR with smearing, GARCH(1,1)-t, EGARCH(1,1)-t | the literature's default benchmarks for daily RV |
| Regularised linear | Ridge, Lasso, ElasticNet on 65 features | tests whether nonlinearity is needed at all |
| Tree ensembles | Random Forest, LightGBM (shallow) | strongest known tabular learner at n ≈ 3 k |
| Sequence deep learning | LSTM (2×48), PatchTST-style patcher, iTransformer-style variate attention | tests the "deep learning wins" prior |
| Compact edge net | 3-layer MLP [65→64→32→1] exported to ONNX | deployment / hardware study, not accuracy |
| Foundation models | — | 📋 not implemented |

Not implemented: XGBoost (named in H2's text but absent), CatBoost, TCN, GRU, N-BEATS,
Temporal Fusion Transformer, HMM, Bayesian SV.

## 9. Risk-management objectives

1. **Point forecast of 5-day variance** → position sizing, margin pre-funding.
2. **Interval forecast** → capital buffer sizing with an explicit, empirically checkable
   coverage target rather than a Gaussian assumption.
3. **1-day VaR/ES** → daily limit monitoring; the project measures whether second-moment
   accuracy is *sufficient* for tails. The answer so far: it is conservative, so not sufficient
   as a calibration, but safe in direction.
4. **Regime label** → decide *which* model to trust, since rankings move across regimes.

## 10. Expected research outputs

| Output | File | Present |
|---|---|---|
| Reproducible data panel + hashes | `data/`, `manifest.json` | ✅ |
| Leakage test suite | `tests/test_no_leakage.py` | ✅ |
| Baseline comparison table | `reports/tables/phase3_baseline_results.md` | ✅ |
| H1 ablation table | `reports/tables/phase4_h1_ablation.md` | ✅ |
| ML comparison table | `reports/tables/phase4_ml_results.md` | ✅ |
| Deep comparison table | `reports/tables/phase5_deep_results.md` | ✅ |
| Regime-conditional tables | `reports/tables/phase6_regime_results.md` | ✅ |
| Conformal coverage table | `reports/tables/phase7_conformal_coverage.md` | ✅ |
| VaR/ES backtest table | `reports/tables/phase7_risk_backtest.md` | ✅ |
| Synthesis report | `reports/FINAL_REPORT.md` | ✅ (with the F3 caveat) |
| Interactive dashboard | `dashboard/app.py` | ❌ broken |
| Hardware benchmark set | `reports/optimization/*.csv` | ✅ |
| Foundation-model comparison | — | 📋 |

## 11. Current limitations (summary)

Full list with severity: [00_PROJECT_AUDIT.md](00_PROJECT_AUDIT.md) and
[research/08_RESEARCH_LIMITATIONS.md](research/08_RESEARCH_LIMITATIONS.md). The five that matter
most for interpreting the results:

1. **Proxy target.** Close-to-close squared returns are a noisy estimator of latent variance;
   QLIKE mitigates ranking distortion but does not remove target noise. No intraday data.
2. **No walk-forward.** Models are fitted once on 2008–2019 and applied unchanged for 4.8 years.
   This measures *stability*, not *adaptivity*; a rolling refit would likely help in 2022–2026.
3. **Small effective sample.** 2 869 daily rows, ~573 non-overlapping 5-day blocks. Any
   conclusion about deep architectures is a statement about this regime, not about Transformers.
4. **Boundary leakage (5 rows)** and **EGARCH non-determinism** — both fixable, both currently
   present.
5. **H4 untested**, H5 weakly tested, ES unbacktested. Do not cite those as established.

## 12. Future extensions

Prioritised with effort estimates: [operations/08_UPGRADING_THE_PROJECT.md](operations/08_UPGRADING_THE_PROJECT.md)
and [research/09_FUTURE_RESEARCH.md](research/09_FUTURE_RESEARCH.md). The three with the best
value-per-hour on this laptop:

1. **Walk-forward refit with purged folds** (validates whether the static 2008–2019 fit is the
   reason VaR is over-conservative in 2022–2026).
2. **Rolling-conformal calibration with a change-point-aware window** (reuse the existing
   conformal code; add a window-selection rule).
3. **Foundation-model zero-shot baseline** (closes H4 honestly; runs on CPU for ~3 k points).
