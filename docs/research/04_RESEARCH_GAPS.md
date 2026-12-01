# 04 — RESEARCH GAPS

> **Honesty requirement (R1).** A gap claim is only defensible after searching the literature. Every gap
> below is stated as *"not addressed by the works this project cites"* rather than *"novel"*. Where a
> search would be needed before claiming originality, that is marked **`[search required]`** with the
> venues to check.

---

## 1. How to read a gap

A gap is only useful if it is (a) real, (b) investigable on this hardware, and (c) worth a reader's
attention. Each entry below is scored on all three. Anything scoring weak goes to the bottom.

| Gap | Real? | Feasible here? | Worth it? | Priority |
|---|---|---|---|---|
| G1 Attribution of cross-asset gains | ✅ | ✅ 1 hour | high | **P1** |
| G2 Change-point-triggered recalibration | ✅ | ✅ 3 days | **high** | **P1** |
| G3 Decision-theoretic evaluation (vol targeting) | ✅ | ✅ 1 day | **very high** | **P1** |
| G4 Foundation models on Indian volatility | ✅ | ⚠️ 2 days + downloads | medium | P2 |
| G5 Regime-conditioned conformal (Mondrian) | ✅ | ✅ 1 day | high | P2 |
| G6 Walk-forward retraining comparison | ✅ | ✅ 1 day | medium | P2 |
| G7 ES backtesting on volatility-scaled VaR | ✅ | ✅ 0.5 day | medium | P2 |
| G8 Multi-horizon generality ($h\in\{1,5,10,22\}$) | ✅ | ✅ 1 day | high | P2 |
| G9 Indian-market HAR extensions (LHAR, HARQ) | ✅ | ✅ 2 days | high | P2 |
| G10 Synthetic stress scenarios (generative) | ✅ | ❌ needs hardware/time | low | P4 |

---

## G1 — Which channel carries the cross-asset gain?

**Why it matters.** H1 is reported as confirmed, but the ablation changes Bank NIFTY *and* India VIX
together. The intermediate set (NIFTY+Bank) recovers only +0.0094 of the +0.068 total QLIKE
improvement, which suggests the implied-volatility block does nearly all the work — but that is
inference, not a test.

**What previous work did.** The HAR-X literature (e.g. Corsi & Renò 2012's leverage extension,
Bollerslev, Patton & Quaedvlieg 2016's HARQ) adds *one* economically-motivated regressor at a time and
tests it. The project's ablation adds a *block*.

**What remains unresolved.** Whether the gain is (a) implied volatility, (b) the variance risk premium,
(c) the banking sector's lead-lag, or (d) simply having 21 more features for LightGBM to split on.

**The experiment.** Four LightGBM runs on validation:
1. NIFTY only (44)
2. NIFTY + Bank only (52)
3. NIFTY + VIX only (58)
4. NIFTY + **21 permuted** cross-asset columns (65) ← the crucial control

DM each against (1). If (4) shows a gain comparable to (3), the result is a capacity effect, not an
information effect — and that would substantially revise H1.

**Feasibility.** 1 hour, CPU only. **Value: high.** This is the single cheapest way to make the
project's headline result defensible.

---

## G2 — Change-point-triggered recalibration

**Why it matters.** H7 fails because HAR-RV fitted on 2008–2019 over-predicts variance in a calmer
2022–2026. The model is not wrong about volatility dynamics; the *level* shifted. A detector plus a
recalibration rule addresses the actual failure mechanism.

**What previous work did.** CUSUM (Page 1954) and BOCPD (Adams & MacKay 2007) detect breaks; Gibbs &
Candès (2021) give an online recalibration with a drift guarantee via ACI. To my knowledge these have
not been combined as *"reset the conformal score buffer at a detected variance break"* and evaluated on
Indian equity data. **`[search required]`** before claiming novelty: check *Journal of Financial
Econometrics*, *International Journal of Forecasting*, and the conformal-prediction literature
(COPA 2024/2025 proceedings).

**What remains unresolved.** Whether detection-and-reset beats plain rolling conformal (which already
adapts, slowly) on coverage *and* width.

**The experiment.**
1. Fit a two-sided CUSUM on $\log r_t^2$ using training data only to set $k,h$.
2. Run over the validation period without refitting; record alarms.
3. Modify `RollingConformalPredictor` to clear its score buffer when an alarm fires.
4. Compare coverage and Winkler interval score against the current rolling predictor on test.

**Feasibility.** 3 days, CPU only. **Value: high** — a concrete, small, defensible research
contribution, and it directly fixes an identified defect.

---

## G3 — Decision-theoretic evaluation via volatility targeting

**Why it matters.** A QLIKE improvement of 0.05 means nothing to a portfolio manager. A vol-targeted
position that raises realised Sharpe or cuts maximum drawdown does. This converts a statistical result
into an economic one — and it is the argument that makes an undergraduate thesis interesting.

**What previous work did.** Volatility targeting is well established (Moreira & Muir 2017, "Volatility-
Managed Portfolios", *Journal of Finance* 72(4) `[verify]`; Harvey et al. 2018, "The Impact of
Volatility Targeting on Equity Returns", *Journal of Portfolio Management* `[verify]`). What is *not*
common is using it to rank *forecasting models* rather than to construct a strategy.

**What remains unresolved.** Whether the model that wins on QLIKE also wins on realised Sharpe — a
genuine possibility that they differ, which would itself be a finding.

**The experiment.**
$$
w_t=\min\!\left(1,\ \frac{\sigma^\star}{\hat\sigma^{\text{ann}}_{t,t+5}}\right),\qquad
r^{\text{port}}_{t+1:t+5}=w_t\sum_{i=1}^{5}r_{t+i}
$$
with $\sigma^\star=10\%$ annualised. Compare constant-weight vs targeted across all 12 models on
2022–2026: annualised return, volatility, Sharpe, max drawdown, turnover. Report a bootstrap CI on the
Sharpe difference.

**Feasibility.** 1 day, CPU only, data already present. **Value: very high.** Do this before anything
else that requires new code.

---

## G4 — Foundation models on Indian equity volatility

**Why it matters.** H4 was pre-registered and never run. The gap is not just scientific; the
repository currently makes a claim it cannot support.

**What previous work did.** See the literature review §7. Two 2026 preprints find foundation models
beating a random walk only marginally on equity returns; neither covers Indian indices or a *variance*
target.

**What remains unresolved.** Whether a covariate-aware foundation model (Chronos-2 with VIX and Bank
NIFTY as covariates) can beat a shallow GBDT when the target is 5-day realised variance.

**The experiment.** Full plan in [../implementation/09_FOUNDATION_MODELS.md](../implementation/09_FOUNDATION_MODELS.md).
Minimum viable version: Chronos-2, context 512, covariates on, 250 test origins, same QLIKE and DM.

**Feasibility.** 2 days plus ~1 GB of downloads. **Value: medium** — the likely answer is "no", which is
still worth having, and it closes an integrity hole.

---

## G5 — Regime-conditioned (Mondrian) conformal

**Why it matters.** H6 reports per-regime coverage *after the fact*. Mondrian conformal would guarantee
it *by construction* within each regime — a strictly stronger and more useful claim for a risk desk.

**What previous work did.** Mondrian/group-conditional conformal is standard (Vovk et al. 2005; see also
Angelopoulos & Bates 2023 §3). Application to regime-labelled financial data is less common
**`[search required]`**.

**What remains unresolved.** Whether per-regime calibration sets are large enough (211 turbulent days in
validation) for the $\lceil(n+1)(1-\alpha)\rceil/n$ correction to be tight at $\alpha=0.05$.

**The experiment.** Compute per-regime score quantiles from validation, apply to test, compare coverage
*and width* per regime against the global rolling band. The interesting result would be a width
reduction in calm periods (where the global band is over-wide).

**Feasibility.** 1 day. **Value: high** — cheap, and it makes the uncertainty section quantitatively
stronger.

---

## G6 — Walk-forward versus single-split evaluation

**Why it matters.** Every reported number comes from **one** training fit. A practitioner retrains
monthly. Whether the ranking survives re-estimation is unknown.

**What previous work did.** Walk-forward is standard practice; the interesting question is not "is it
better" but "does it change the *ranking*".

**The experiment.** Expanding-window re-estimation at every validation origin for the cheap models (HAR,
Ridge, LightGBM: 0.004–0.064 s per fit → ~35 s total). Compare mean QLIKE and the model ranking against
the single-fit results. Deep models are excluded for cost — and that exclusion is itself a finding worth
stating.

**Feasibility.** 1 day. **Value: medium-high**, because it tests the robustness of the project's central
comparison.

---

## G7 — ES backtesting on volatility-scaled VaR

**Why it matters.** H7's stated falsification condition names ES, and no ES test exists. This is a gap
between the pre-registered hypothesis and the executed analysis.

**What previous work did.** Acerbi & Szekely (2014) give $Z_1$ and $Z_2$ statistics requiring only the
VaR and ES series and the realised returns — both of which the project already computes.

**The experiment.** Implement $Z_1$ (tail mean consistency); report it at 95 % and 99 %; note that a
*conservative* VaR will also produce a conservative ES, so $Z_1$ may sit above 1, which is the
over-conservative signature.

**Feasibility.** Half a day. **Value: medium** (completes the hypothesis rather than extending it).

---

## G8 — Multi-horizon generality

**Why it matters.** Everything is $h=5$. If the conclusions flip at $h=1$ or $h=22$, the paper's scope
is narrower than it appears — and the reader deserves to know.

**What previous work did.** The HAR literature routinely reports $h\in\{1,5,22\}$.

**The experiment.** The target function already takes `horizon`; features are horizon-agnostic. Rerun
`build_features.py` + the baseline/ML scripts for $h\in\{1,5,10,22\}$. Sweep the DM $q$ accordingly
($q=h-1$).

**Feasibility.** 1 day (mostly rerunning). **Value: high** — cheap generality, and it would let you say
something about the horizon-dependence of the ML advantage, which is a real research question.

---

## G9 — Indian-market HAR extensions

**Why it matters.** H1 is "cross-asset information helps". The HAR literature already has *cheaper*
extensions that add information without 21 features: leverage (LHAR) and measurement error (HARQ). If a
4-regressor LHAR matches a 65-feature LightGBM, the project's story changes substantially — the extra
complexity is not earning its keep.

**What previous work did.** Corsi & Renò (2012) LHAR; Bollerslev, Patton & Quaedvlieg (2016) HARQ.

**The experiment.** Add (a) a negative-return term, (b) `cross_vix_level`, (c) both, to `HarRvModel`.
Four OLS fits, four DM tests, one afternoon. This is the fairest possible challenge to H2.

**Feasibility.** 2 days including careful write-up. **Value: high** — it is the strongest possible test
of whether ML is adding anything beyond a well-specified linear model.

---

## G10 — Synthetic stress scenarios

**Why it matters.** 2022–2026 contains no GFC-scale event. Evaluating a risk model on a calm period
tells you little about its crisis behaviour.

**What previous work did.** Generative time-series models (TimeGAN, diffusion-based) and block
bootstrap resampling are both used to synthesise stress paths.

**What remains unresolved.** Whether a model calibrated on 2008–2019 behaves sensibly on paths generated
to resemble 2008.

**The experiment.** Block-bootstrap the 2008–2009 return sequence (block 20) to create 500 synthetic
5-day windows; evaluate each model's VaR coverage on them. Report the breach rate. This is honest
stress testing with no generative model needed.

**Feasibility.** 2 days. **Value: medium** (the block bootstrap version is cheap and defensible; a
generative model is not worth the effort here).

---

## 11. What is NOT a gap (avoid these claims)

| Tempting claim | Why it fails |
|---|---|
| "First to apply HAR to Indian equities" | almost certainly false; Indian volatility literature is old and extensive `[search required]` |
| "First to use conformal prediction in finance" | false — Stankeviciute et al. (2021) and others predate this |
| "First to compare Transformers and GARCH" | false — a large 2023–2025 literature does exactly this |
| "Novel QLIKE-based evaluation" | QLIKE evaluation is standard since Patton (2011) |
| "Novel use of VIX as a predictor" | VIX/HAR-X is a well-established line |
| "First GPU/NPU benchmark of volatility models" | benchmarking claims are rarely novel and hard to verify |

The defensible novelty in this project is narrower and more specific:
**(a)** a careful, leak-audited evaluation on NIFTY 50 with QLIKE and HAC-corrected DM tests;
**(b)** a change-point-triggered conformal recalibration (if built);
**(c)** a decision-theoretic comparison via volatility targeting (if built);
**(d)** an honest heterogeneous-hardware profile including measured *non*-speedups.

Each of those is a paragraph, not a paper — which is exactly right for a strong undergraduate project.

---

## 12. Prioritised plan

| Order | Gap | Time | Why first |
|---|---|---|---|
| 1 | **G1** attribution + permuted control | 1 h | makes the headline result defensible |
| 2 | **G3** vol targeting | 1 day | converts statistics into economics |
| 3 | **G9** LHAR/HARQ challenge | 2 days | the fairest test of H2 |
| 4 | **G2** change-point recalibration | 3 days | the novel-enough contribution |
| 5 | **G8** multi-horizon | 1 day | cheap generality |
| 6 | **G5** Mondrian conformal | 1 day | strengthens H6 |
| 7 | **G7** ES backtest | 0.5 day | closes H7 |
| 8 | **G6** walk-forward | 1 day | robustness |
| 9 | **G4** foundation models | 2 days | closes the integrity hole |
| 10 | **G10** stress paths | 2 days | nice-to-have |

Total: ~2.5 weeks of focused work, all CPU-feasible except G4.

---

## Next

[05_EXPERIMENTAL_DESIGN.md](05_EXPERIMENTAL_DESIGN.md) — the protocol that keeps all of this honest.
