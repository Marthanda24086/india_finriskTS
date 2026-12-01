# 09 — FUTURE RESEARCH

Directions worth pursuing, ranked by **value ÷ cost on this hardware**. Each entry states the question,
why it is interesting, the minimum viable experiment, what it would take, and what would make it
publishable.

---

## Tier 1 — do these next (days, not weeks)

### F1. Decision-theoretic evaluation via volatility targeting

**Question.** Does the model that wins on QLIKE also win in an actual portfolio?

**Why it matters.** A 0.05 QLIKE difference means nothing to an investor. A vol-targeted position with
higher realised Sharpe and lower drawdown does. This converts a statistical result into an economic one
and is the single highest-value addition available.

**Minimum experiment.**
$$
w_t=\min\!\left(1,\frac{0.10}{\hat\sigma^{\text{ann}}_{t,t+5}}\right),\quad
r^{\text{port}}_{t+1:t+5}=w_t\!\!\sum_{i=1}^{5}r_{t+i}
$$
Compare all 12 models' forecasts used as sizing signals on 2022–2026: annualised return, volatility,
Sharpe, max drawdown, turnover. Bootstrap CI on the Sharpe difference.

**Cost.** 1 day, CPU only, data already present. **Publishable if:** the ranking by Sharpe differs from
the ranking by QLIKE — a genuinely interesting negative-result-in-reverse.

---

### F2. Change-point-triggered conformal recalibration

**Question.** Does detecting a variance break and resetting the calibration buffer improve interval
coverage *and* width?

**Why it matters.** H6 currently adapts implicitly via a rolling window. An explicit break detector is
the mechanism the data actually calls for (the 2022 level shift is the reason split conformal
under-covers). This is the most defensible "novel-enough" contribution in reach.

**Minimum experiment.** CUSUM on $\log r_t^2$ (thresholds from training only) → reset
`RollingConformalPredictor`'s score buffer on alarm → compare coverage and Winkler score vs plain
rolling.

**Cost.** 3 days. **Search required before claiming novelty:** *International Journal of Forecasting*,
*Journal of Financial Econometrics*, COPA proceedings.

---

### F3. Channel attribution with a permuted control

**Question.** Is H1's gain information or capacity?

**Why it matters.** It determines whether the project's headline result means what it says.

**Minimum experiment.** Four LightGBM runs: NIFTY-only, +Bank, +VIX, +21 permuted columns.

**Cost.** 2 minutes. **Do this first** — it is the cheapest possible strengthening of the main claim.

---

### F4. A linear challenge: HAR-X, LHAR, HARQ

**Question.** Can a 4-regressor linear model match a 65-feature gradient-boosted one?

**Why it matters.** If yes, the ML narrative collapses to "a better linear model would have sufficed",
which is a *more* interesting finding than "ML wins".

**Minimum experiment.** Add VIX, a negative-return term, and an RV-error term to `HarRvModel`; DM each
against HAR-RV and against LightGBM.

**Cost.** 30 minutes. **Publishable as:** a rare honest accounting of how much of an ML gain is
recoverable by a well-specified econometric model.

---

## Tier 2 — worthwhile extensions (weeks)

### F5. Multi-horizon generality

$h\in\{1,5,10,22\}$. Expect the ML advantage to grow with horizon. If it shrinks, the story is wrong and
you need to know. **Cost:** 1 day of reruns.

### F6. Regime modelling with a proper HMM

Replace the threshold rule with a 3-state Gaussian HMM on $\log r_t^2$, using **filtered** probabilities
only (never smoothed — that is leakage). Then either (a) use the filtered probability as a feature, or
(b) build a mixture-of-experts. **Cost:** 3 days. **Risk:** identification is fragile at 2.8 k samples;
fit on train only, 10 restarts, BIC for $K$.

### F7. Foundation models (closing H4)

Zero-shot Chronos-2 with covariates, context 512, 250 origins. **Cost:** 2 days plus downloads.
**Expected:** a negative result, which is still worth having and closes an integrity hole.

### F8. Multi-asset replication

Repeat the whole pipeline on `^NSEBANK` and 2–3 NIFTY constituents. **Cost:** 2 days (pipeline is
parameterised). **Value:** high — turns a single-asset study into a robustness result.

### F9. Intraday realised variance

Replace $\sum r^2$ with a 5-minute RV estimator. **Cost:** depends entirely on data access; NSE intraday
is not free. **Value:** highest scientific value of anything on this list, and the least feasible.

---

## Tier 3 — research directions (months, or a dissertation)

### F10. Bayesian volatility forecasting

A Bayesian HAR with a hierarchical prior over regimes; posterior predictive intervals instead of
conformal. **Why:** gives intervals with an explicit model rather than an exchangeability assumption.
**Cost:** 2 weeks. **Feasibility:** a 4-parameter model needs only a Laplace approximation — no MCMC
library required.

### F11. Event-aware forecasting

Condition on scheduled events (RBI policy dates, budget, expiry weeks, earnings) and unscheduled shocks
(geopolitical). **Why:** Indian volatility has clear event structure that no feature in the current set
captures. **Cost:** 1–2 weeks (requires an event calendar, which must be sourced carefully).

### F12. Generative stress scenarios

Train a conditional generative model (or use block bootstrap as the cheap version) to synthesise 2008-like
paths, then evaluate risk models on them. **Why:** the test period has no crisis. **Cost:** 1 week for
the bootstrap version; a month for a diffusion model, with little added value at this data size.

### F13. Online learning / adaptive ensembles

Exponentially-weighted model averaging over the 12 forecasts, with weights updated by realised loss.
**Why:** it directly addresses regime-dependence (H5) without needing to detect regimes. **Cost:** 3 days.
**This is arguably the most promising modelling direction** — it is simple, has a strong literature
(Hansen-type combining), and would likely beat every individual model on QLIKE.

### F14. Explainability under regimes

SHAP values computed separately in calm and turbulent periods. **Why:** answers "which features matter
*when*", which is the question a risk desk asks. **Cost:** 3 days. **Feasibility:** `shap` is a light
dependency.

---

## Tier 4 — hardware and deployment (only if the goal is engineering)

### F15. NPU deployment, done properly

Install the Ryzen AI stack, get `VitisAIExecutionProvider` visible, compile the MLP, and report
latency/energy/accuracy. **Cost:** 1–2 weeks, mostly version-compatibility fights. **Expected payoff:**
low, because the CPU already runs the model in 85 µs. **Do it only if** the project's framing is
"heterogeneous computing for finance" rather than "volatility forecasting".

### F16. Sustained GPU characterisation

Measure throughput under 30-minute sustained load, report throttling, and derive the real speedup. **Cost:**
half a day. **Value:** makes the 10.66× claim defensible.

### F17. ONNX + INT8 with per-regime error analysis

Quantise, then evaluate error by regime. **Why:** the tail is where quantisation hurts and where risk
models live. **Cost:** 2 days. **Value:** medium; a good discussion-section table.

---

## What to build, in order

| # | Item | Time | Reason |
|---|---|---|---|
| 1 | **F3** permuted control | 2 min | defends the headline claim |
| 2 | **F4** HAR-X/LHAR challenge | 30 min | tests whether ML is necessary |
| 3 | **F1** vol targeting | 1 day | economic significance |
| 4 | **F2** change-point conformal | 3 days | the novel-enough contribution |
| 5 | **F13** adaptive ensemble | 3 days | likely the best model |
| 6 | **F5** multi-horizon | 1 day | generality |
| 7 | **F8** multi-asset | 2 days | robustness |
| 8 | **F7** foundation models | 2 days | closes H4 |
| 9 | **F6** HMM | 3 days | proper regime modelling |
| 10 | **F14** regime SHAP | 3 days | interpretability |
| 11 | F10–F12, F15–F17 | — | dissertation scale |

Items 1–5 total about **eight working days** and would turn this from "a solid course project" into
"a workshop paper with a clear contribution". Items 6–9 add robustness and completeness.

---

## Portfolio framing

If the goal is a research portfolio, the strongest narrative is not "I built 12 models". It is:

> *I built a leak-audited evaluation harness for Indian equity volatility, found that shallow gradient
> boosting beats both econometric baselines and sequence Transformers at this sample size, showed that a
> static conformal calibration under-covers after a regime shift while a rolling online update does not,
> and then demonstrated that the improvement survives neither the multiplicity correction nor a
> well-specified linear alternative — except in a volatility-targeted portfolio, where it does.*

That sentence is honest, has a negative result in the middle, and ends with something an employer cares
about. It requires F1, F3, F4 and a multiplicity table — roughly **two days of work** beyond what exists.

---

## What not to pursue

| Tempting direction | Why not |
|---|---|
| Bigger Transformers | 2.9 k samples; capacity is not the constraint |
| RL for trading | a different project, and the data cannot support it |
| A generative financial model | needs far more data and compute than 16 GB / 8 GB allows |
| Novel GARCH variants | crowded field, marginal gains |
| "First to…" claims about India | almost certainly false; the Indian literature is old and extensive `[search required]` |
| A dashboard as the deliverable | it is a viewer, not a contribution |

---

## Exercises

1. **Rank your own list.** Take the 17 directions above and re-rank them for *your* goals (paper,
   placement, PhD application). Justify any reordering.
2. **Cost F1 properly.** Write the experiment card for vol targeting using the template in
   [05_EXPERIMENTAL_DESIGN.md](05_EXPERIMENTAL_DESIGN.md) §9, before coding.
3. **Pre-register F2.** Write the hypothesis, threshold and falsification condition for the
   change-point conformal experiment *before* running it.
4. **Estimate F8's cost.** What would break if you swapped `^NSEI` for `^NSEBANK`? List every hardcoded
   assumption.
5. **Write the abstract.** Draft the six-sentence abstract implied by the portfolio paragraph above. If
   you cannot, you do not yet know what the project found.

---

## Next

The research handbook ends here. Continue with the learning roadmap at
[../learning/01_LEARNING_ROADMAP.md](../learning/01_LEARNING_ROADMAP.md), or the operations manual at
[../operations/01_COMMAND_REFERENCE.md](../operations/01_COMMAND_REFERENCE.md).
