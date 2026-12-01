# 01 — LEARNING ROADMAP

An 12-week plan that takes you from "I know Python and linear algebra" to "I can extend this project
independently". Each week pairs **theory → paper → code → exercise → self-check**.

Assumed background: Python, C, DSA, linear algebra, calculus, basic financial services/FinTech. **No**
assumed knowledge of econometrics, stochastic processes, or deep learning theory.

Time budget: 12–15 hours/week. If you have 6 hours/week, run the 12-week plan over 24 weeks; do not
skip the exercises, because reading without doing is what produces people who cannot debug a GARCH fit.

---

## Week 1 — Financial data and the shape of the problem

| | |
|---|---|
| **Objective** | Understand why volatility, not price, is the target; be able to compute returns and describe stylised facts |
| **Prerequisites** | logarithms, basic statistics |
| **Theory** | [concepts/03](../concepts/03_FINANCIAL_MARKETS.md), [concepts/04](../concepts/04_FINANCIAL_TIME_SERIES.md) |
| **Papers** | none — start with the code |
| **Code to read** | `data/providers.py`, `data/alignment.py`, `features/returns.py`, `targets/realised_volatility.py` |
| **Run** | `python scripts/download_data.py`, `python scripts/validate_data.py` |
| **Exercise** | Compute log returns by hand for 5 days; verify against `compute_log_returns`. Then compute $RV_{t,t+5}$ for one origin and check it against the parquet. |
| **Self-check** | Can you explain, without notes, why $\ln(P_t/P_{t-1})$ is preferred over $(P_t-P_{t-1})/P_{t-1}$ and one situation where the opposite is true? |
| **Deliverable** | A one-page note: "what this project forecasts and why" |

---

## Week 2 — Probability and statistical inference

| | |
|---|---|
| **Objective** | Understand MLE, confidence intervals, hypothesis tests, and why financial returns are not Gaussian |
| **Theory** | [concepts/02](../concepts/02_PROBABILITY_AND_STATISTICS.md) |
| **Paper** | Patton (2011), *J. Econometrics* 160(1) — read it twice |
| **Code** | `data/preprocessing.py` (`compute_qlike`), `models/evaluation.py` (`diebold_mariano_test`) |
| **Exercise** | Derive the QLIKE minimiser by hand. Then prove numerically (grid search) that the mean QLIKE is minimised at $h=y$. |
| **Self-check** | Why is a loss function that is *robust to proxy noise* necessary here? What breaks with MSE? |
| **Deliverable** | Hand-written derivation of QLIKE's first-order condition, plus a plot of QLIKE vs $h/y$ |

---

## Week 3 — Time series and volatility econometrics

| | |
|---|---|
| **Objective** | Derive GARCH(1,1), understand persistence, and follow HAR-RV's construction |
| **Theory** | [concepts/05](../concepts/05_VOLATILITY_MODELLING.md), [concepts/06](../concepts/06_ECONOMETRICS.md) |
| **Papers** | Bollerslev (1986); Corsi (2009) |
| **Code** | `models/garch.py`, `models/har.py` |
| **Run** | `python scripts/run_baselines.py` |
| **Exercise** | Derive $\mathbb E_t[\sigma^2_{t+k}]$ for GARCH(1,1) and show it converges to $\omega/(1-\alpha-\beta)$ as $k\to\infty$. Then verify the code's 5-day sum against your formula. |
| **Self-check** | What does $\alpha+\beta=1$ mean? Why does EGARCH need simulation but GARCH does not? |
| **Deliverable** | A derivation sheet for GARCH multi-step forecasting, validated numerically |

---

## Week 4 — Classical machine learning

| | |
|---|---|
| **Objective** | Understand regularisation, trees, boosting, and bias–variance on small samples |
| **Theory** | [concepts/07](../concepts/07_MACHINE_LEARNING.md) |
| **Papers** | Breiman (2001); Friedman (2001); Gu, Kelly & Xiu (2020) for the finance framing |
| **Code** | `models/ml_models.py`, `scripts/run_ml_experiments.py` |
| **Run** | `python scripts/run_ml_experiments.py` |
| **Exercise** | Fit Ridge with $\alpha\in\{0.01,\dots,100\}$, plot validation QLIKE vs $\alpha$, and explain the shape using effective degrees of freedom. |
| **Self-check** | Why can a tree not extrapolate, and why does that matter for 2022–2026? |
| **Deliverable** | The Ridge path plot plus a paragraph on collinearity in the volatility block |

---

## Week 5 — Deep learning fundamentals

| | |
|---|---|
| **Objective** | Backpropagation, optimisers, regularisation, and the sequence-modelling toolkit |
| **Theory** | [concepts/08](../concepts/08_DEEP_LEARNING.md) |
| **Paper** | Hochreiter & Schmidhuber (1997); read Bai, Kolter & Koltun (2018) for the TCN contrast |
| **Code** | `models/deep_models.py` (`LSTMVolatilityNet`, `SequenceDataset`) |
| **Exercise** | Implement a 2-layer MLP from scratch in NumPy with manual backprop; verify with `torch.autograd.gradcheck`. |
| **Self-check** | Write the LSTM gate equations from memory. Why does the additive cell state help? |
| **Deliverable** | Your NumPy MLP passing a gradient check |

---

## Week 6 — Transformers and attention

| | |
|---|---|
| **Objective** | Attention from first principles; understand patching and why context length decides everything |
| **Theory** | [concepts/09](../concepts/09_TRANSFORMERS_AND_ATTENTION.md) |
| **Papers** | Vaswani et al. (2017); Zeng et al. (2023) — the sceptical one; Nie et al. (2023) |
| **Code** | `PatchTSTVolatilityNet`, `iTransformerVolatilityNet` |
| **Exercise** | Compute a 2-token attention example by hand (§3 of the concept file), then verify in NumPy. Then count the parameters in the implemented PatchTST and find which layer dominates. |
| **Self-check** | Why does the project's PatchTST head make it *not* the paper's model? What would you change? |
| **Deliverable** | A parameter-count table for both Transformer models, by layer |

---

## Week 7 — Uncertainty and conformal prediction

| | |
|---|---|
| **Objective** | Understand coverage vs sharpness, the conformal guarantee, and why it fails here |
| **Theory** | [concepts/14](../concepts/14_PROBABILISTIC_FORECASTING.md), [concepts/15](../concepts/15_CONFORMAL_PREDICTION.md) |
| **Papers** | Lei et al. (2018); Angelopoulos & Bates (2023); Gibbs & Candès (2021) |
| **Code** | `uncertainty/conformal.py` |
| **Run** | `python scripts/run_uncertainty_experiments.py` |
| **Exercise** | Implement split conformal from scratch in 10 lines and verify against `SplitConformalPredictor`. Then compute the effective sample size of the rolling buffer. |
| **Self-check** | State the exchangeability assumption precisely and list the four ways this data violates it. |
| **Deliverable** | A note proving you can state the guarantee and its failure modes |

---

## Week 8 — Risk measurement and backtesting

| | |
|---|---|
| **Objective** | VaR, ES, backtests, and what "VaR rejected" actually means |
| **Theory** | [concepts/16](../concepts/16_FINANCIAL_RISK_MEASUREMENT.md) |
| **Papers** | Kupiec (1995); Christoffersen (1998); Acerbi & Szekely (2014) |
| **Code** | `uncertainty/risk_metrics.py` |
| **Exercise** | Recompute $LR_{POF}$ for the 99 % case by hand and match 7.091. Then implement Acerbi–Szekely $Z_1$. |
| **Self-check** | Why is ES coherent and VaR not? Why does the project's VaR over-cover? |
| **Deliverable** | A hand computation matching the code to 3 decimal places |

---

## Week 9 — Regimes, change points, Bayesian thinking

| | |
|---|---|
| **Objective** | Latent states, filtering vs smoothing, and online change detection |
| **Theory** | [concepts/11](../concepts/11_BAYESIAN_MODELLING.md), [concepts/12](../concepts/12_MARKET_REGIME_DETECTION.md), [concepts/13](../concepts/13_CHANGE_POINT_DETECTION.md) |
| **Papers** | Hamilton (1989); Adams & MacKay (2007) |
| **Code** | `regimes/detector.py`, `regimes/evaluation.py` |
| **Exercise** | Implement a 3-state Gaussian HMM forward pass in log space (~40 lines). Validate on simulated data with known parameters. Then run it on $\log r_t^2$ and plot filtered probabilities through March 2020. |
| **Self-check** | Why is using smoothed states in a backtest leakage? How much would you overstate performance? |
| **Deliverable** | A working forward pass plus a filtered-probability plot |

---

## Week 10 — Foundation models and modern forecasting

| | |
|---|---|
| **Objective** | Understand pretrained forecasters and evaluate the claim critically |
| **Theory** | [concepts/10](../concepts/10_TIME_SERIES_FOUNDATION_MODELS.md) |
| **Papers** | Chronos-2 (arXiv:2510.15821); TimesFM (arXiv:2310.10688 v1); GIFT-Eval (arXiv:2410.10393) |
| **Code** | none — this is not implemented (audit F3) |
| **Exercise** | Run Chronos-2 zero-shot on a synthetic GARCH path. Does the interval widen after a variance jump? Then cost one forward pass at context 512 on your hardware. |
| **Self-check** | Name three reasons a model pretrained on electricity demand may fail on equity returns. |
| **Deliverable** | A model-card comparison table for three foundation models, with licences |

---

## Week 11 — Hardware and performance engineering

| | |
|---|---|
| **Objective** | Measure honestly; understand when accelerators help and when they cannot |
| **Theory** | [concepts/17](../concepts/17_HARDWARE_ACCELERATION.md), [hardware/01](../hardware/01_SYSTEM_HARDWARE.md)–[03](../hardware/03_RTX_5060_CUDA.md) |
| **Code** | `hardware/*.py`, `models/mlp_onnx.py` |
| **Run** | all four `scripts/benchmark_*.py` |
| **Exercise** | Reproduce the thread-scaling table. Then explain the LSTM's 0.91× GPU ratio using arithmetic intensity. |
| **Self-check** | Why is `torch.cuda.is_available()` insufficient? Why is 16 threads slower than 8? |
| **Deliverable** | Your own benchmark table, with medians and IQRs |

---

## Week 12 — Research methodology and your own experiment

| | |
|---|---|
| **Objective** | Design and execute one original experiment, end to end |
| **Theory** | [research/05](../research/05_EXPERIMENTAL_DESIGN.md), [research/07](../research/07_STATISTICAL_INFERENCE.md) |
| **Papers** | López de Prado (2018) ch. 7; Bailey et al. (2014) |
| **Code** | the whole repository |
| **Exercise** | Pick one gap from [research/04](../research/04_RESEARCH_GAPS.md) (recommend G1 or G3). Write the experiment card *before* coding. Run it. Report it with a bootstrap CI and an honest limitations paragraph. |
| **Self-check** | Did you state a result that could have come out the other way? If not, redesign. |
| **Deliverable** | A 2-page write-up in `docs/templates/EXPERIMENT_TEMPLATE.md` format |

---

## Weekly rhythm (repeat every week)

| Day | Activity |
|---|---|
| Mon | Read the concept file; write down three questions |
| Tue | Read the paper's abstract, intro, method; skip experiments |
| Wed | Read the code path end to end; draw it |
| Thu | Do the exercise; expect to be stuck for an hour |
| Fri | Finish the exercise; run the self-check |
| Sat | Write the deliverable; connect it to the project's results |
| Sun | Rest, or revisit last week's questions |

---

## Milestones and how to know you have hit them

| Week | Milestone | Test |
|---|---|---|
| 3 | You can derive a GARCH forecast | Derive it on paper from memory |
| 6 | You can explain attention with numbers | Do the 2-token example without notes |
| 8 | You can read a VaR backtest | Explain why H7 was rejected |
| 9 | You understand filtering vs smoothing | Explain the leakage risk in one sentence |
| 11 | You can benchmark honestly | Explain why your GPU is idle at batch 32 |
| 12 | You can design an experiment | Your card has a falsification condition |

---

## What to skip if you are short on time

Priority order for a compressed version:

1. Weeks 1–3 (foundations) — **never skip**
2. Week 7 (uncertainty) — the project's second contribution
3. Week 12 (method) — what makes it research
4. Weeks 4–6 (models) — read, do not implement from scratch
5. Weeks 8–9 — read only
6. Weeks 10–11 — read only

Skipping the foundations to get to Transformers is the most common way to end up unable to debug
anything.

---

## Next

[02_PREREQUISITE_MATHEMATICS.md](02_PREREQUISITE_MATHEMATICS.md) — precisely what maths you need, ranked.
