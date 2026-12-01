# 02 — RESEARCH HYPOTHESES

Each hypothesis below is written as a **testable design**: null, alternative, the exact test, the metric,
the decision rule, the confounders, and what the project actually found. Nothing here is presented as
proven beyond what the executed code establishes.

---

## H1 — Cross-asset information improves forecasts

| | |
|---|---|
| **H₀** | The QLIKE difference between a NIFTY-only feature set and the full multivariate set is zero: $\mathbb E[d_t]=0$ |
| **H₁** | The full set has lower QLIKE: $\mathbb E[d_t]>0$ where $d_t=L_{NIFTY}-L_{FULL}$ |
| **Test** | Diebold–Mariano, QLIKE loss, Bartlett/Newey–West at $q=h-1=4$, two-sided p, α=0.05 |
| **Data** | LightGBM, train 2008–2019, evaluate 2020–2021 (498 days) |
| **Result** | 44 feats −6.2251 → 65 feats −6.2932; DM **+2.646, p=0.0082** |
| **Verdict** | **Supported** |

**Confounders the current test does not remove:**

1. **Two channels change at once.** "NIFTY only" excludes all 15 `cross_*` features; "full" adds Bank
   NIFTY *and* VIX. The intermediate set (NIFTY+Bank, −6.2345) gains only +0.0094 of the +0.068 total,
   which suggests the VIX/VRP block carries nearly all the signal — but that is inference, not a test.
2. **Feature-count effect.** Going from 44 to 65 features gives LightGBM more splits to work with even
   if the new features were noise. A control with 21 *permuted* features would separate "more features"
   from "these features".
3. **Hyper-parameters were not tuned on either set**, so the comparison is fair in that respect but
   both sides are untuned.

**Falsification would have looked like:** p > 0.05, or a *negative* DM statistic.

**Cheap strengthening experiment:** add a "NIFTY + VIX only" subset and a "shuffled-cross-asset" control.
Two runs, ~10 minutes, and it converts H1 from "supported" to "attributed".

---

## H2 — ML beats econometric baselines

| | |
|---|---|
| **H₀** | $\mathbb E[L_{HAR}-L_{ML}]=0$ |
| **H₁** | $\mathbb E[L_{HAR}-L_{ML}]>0$ |
| **Test** | DM vs HAR-RV, QLIKE, $q=4$, α=0.05 |
| **Result** | Random Forest −6.3134, DM **+3.085, p=0.0020**; LightGBM −6.2932, DM **+2.313, p=0.0207**; Ridge, Lasso, ElasticNet all p>0.12 |
| **Verdict** | **Supported for tree ensembles only** |

**The important nuance:** the *linear* ML models do not beat HAR. So H2 as stated ("ML beats
econometrics") is really "**non-linearity** beats econometrics", which is a sharper and more interesting
finding. Write it that way.

**Confounders:**
- HAR-RV is a 3-parameter model; the trees use 65 features. Part of the gain is information, part is
  capacity.
- The trees are *not* tuned; a tuned HAR-X with VIX might close the gap (see the H1 note).
- QLIKE and MSE disagree in ranking (Ridge has the best MSE among linear models), i.e. the conclusion
  is loss-dependent. Report both.

---

## H3 — Deep sequence models beat gradient boosting

| | |
|---|---|
| **H₀** | $\mathbb E[L_{LGBM}-L_{DEEP}]\le 0$ (deep is not better) |
| **H₁** | deep is better |
| **Test** | DM vs LightGBM, QLIKE, $q=4$ |
| **Result** | LSTM −6.3117, p=0.5789 (parity); PatchTST −6.1456, p=0.0108 (**worse**); iTransformer −6.0645, p=0.0281 (**worse**) |
| **Verdict** | **Supported** (deep does *not* beat boosting) |

**The caveat that must accompany this result:** the PatchTST implementation is a patch-based Transformer
with a **channel-mixing 3 456→32 head**, not the paper's channel-independent head (audit F16). So the
comparison establishes something narrower than the literature claim:

> *At 30-day context, ~2 840 training windows and 25 fixed epochs, this patch-Transformer
> implementation underperforms shallow gradient boosting.*

It does **not** establish that PatchTST would fail. Fixing the head is a 2-hour experiment and would
materially strengthen or overturn the finding — which is exactly why it is Priority 1.

**Also relevant:** the LSTM reaching parity is the interesting positive result. A recurrent model with
30 k parameters matching a 200-tree ensemble on 2.8 k samples is not nothing.

---

## H4 — Foundation models improve generalisation

| | |
|---|---|
| **H₀** | zero-shot foundation-model QLIKE equals the best conventional model's |
| **H₁** | it is lower |
| **Test** | DM, QLIKE, $q=4$, on the frozen test window |
| **Result** | **NO EXPERIMENT EXISTS** |
| **Verdict** | **NOT TESTED** |

This is the integrity defect (audit F3). `docs/hypotheses.md` pre-registered H4 as foundation models;
`reports/FINAL_REPORT.md` reports "H4 (Domain Realism) — CONFIRMED" with no code, no run and no citation.

**Restated so it is falsifiable and cheap** (recommended replacement):

> **H4′:** A zero-shot open-weight time-series foundation model (Chronos-2, context 512, covariates
> enabled) will **not** achieve lower QLIKE than LightGBM on 5-day realised variance at the 5 % level.

Rationale for the negative direction: the pretraining corpora are dominated by seasonal, bounded,
low-noise series; the target here is a latent variance, not a level; and independent 2026 preprints find
foundation models beating a random walk only marginally on equity returns (arXiv:2606.27100,
arXiv:2610.25822). Stating the expected direction in advance is what makes a negative result publishable.

Build plan: [../implementation/09_FOUNDATION_MODELS.md](../implementation/09_FOUNDATION_MODELS.md).

---

## H5 — Forecast rankings change across regimes

| | |
|---|---|
| **H₀** | the ranking of models by QLIKE is the same in calm and turbulent regimes |
| **H₁** | it differs |
| **Test used** | Spearman rank correlation between calm and turbulent rankings; "supported if ρ < 0.90" |
| **Result** | ρ = **+0.385**, p = 0.217 → reported "CONFIRMED" |
| **Verdict** | **Not established** |

Three problems (audit F8):

1. **A non-significant correlation is not evidence of difference.** With 12 models, ρ's standard error is
   roughly 0.3, so 0.385 is indistinguishable from both 0 and 1. Reading p=0.217 as support inverts the
   logic of a hypothesis test.
2. **The 0.90 threshold is arbitrary** and unrelated to H5's stated falsification ("a single model
   dominates all regimes").
3. **The samples are small:** 115 calm and 211 turbulent days. Per-regime QLIKE has wide error bars.

**A defensible redesign:**

| Step | Method |
|---|---|
| 1 | For each regime, compute per-model mean QLIKE with a **block bootstrap** CI (block = 20 days) |
| 2 | Test the specific claim "the calm-#1 is not top-3 in turbulent" with a **permutation** null (shuffle regime labels within the validation window, holding the model set fixed) |
| 3 | Report the rank-inversion count and its null distribution, not a correlation |

The descriptive finding is nonetheless real and worth reporting as such: **Ridge is #2 in calm
(−7.3371) and #9 in turbulent (−5.2840), while LSTM and RF lead in turbulent.** That pattern is
economically sensible (linear extrapolation fails under stress) and should be presented as an
observation to be tested, not as a tested hypothesis.

---

## H6 — Conformal intervals maintain nominal coverage

| | |
|---|---|
| **H₀** | coverage = nominal |
| **H₁** | coverage ≠ nominal |
| **Test** | empirical coverage over 1 187 test days, per regime |
| **Result** | rolling: 90.1 / 95.0 / 99.4 %; split: 86.2 / 92.2 / 98.9 % |
| **Verdict** | **empirical observation** — not a guaranteed coverage result |

Why the guarantee does not apply: split/rolling conformal's finite-sample bound needs **exchangeability**.
Financial time series violate it four ways — serial dependence, heteroskedasticity, overlapping 5-day
targets, and a regime shift between calibration (2020–2021) and evaluation (2022–2026).

So the correct claim is:

> Rolling conformal intervals achieved empirical coverage within ~1 pp of nominal at 90/95/99 % over
> 1 187 out-of-sample days, whereas a static split-conformal calibration under-covered at 90 % (86.2 %).
> Because the rolling procedure updates its quantile from realised outcomes, it is an online algorithm
> (Gibbs & Candès 2021) rather than a split-conformal guarantee.

**Decision rule problem:** the script accepts "empirical ≥ nominal − 5 pp". That tolerance is too loose
to be informative (it accepts 85 % coverage for a 90 % claim) and it contradicts `DECISIONS.md` D20.
Tighten to ±2 pp and re-state the verdict.

**Missing control:** nothing tests whether the intervals are *usefully narrow*. Add the Winkler interval
score, or the finding reduces to "wide intervals cover".

---

## H7 — VaR and ES are adequate

| | |
|---|---|
| **H₀** | the breach rate equals nominal and breaches are independent |
| **H₁** | either fails |
| **Test** | Kupiec POF (χ²₁) and Christoffersen CC (χ²₂) |
| **Result** | 95 %: 20/1187 breaches (1.685 %), LR_POF 36.549, p<0.0001 → **reject**; 99 %: 4/1187 (0.337 %), LR_POF 7.091, p=0.0077 → **reject** |
| **Verdict** | **Rejected — conservative direction** |

**Interpretation the report gets right:** too few breaches means over-reservation of capital, the benign
failure mode. Root cause: HAR-RV fitted on 2008–2019 (GFC included) predicting a calmer 2022–2026.

**Two design defects that make the test unfair to the model:**

1. **Overlapping origins.** Evaluating a 5-day forecast at every daily origin makes breaches
   autocorrelated by construction, so $LR_{IND}$ rejects regardless of model quality. The 95 % result
   (LR_CC 37.235) is partly an artefact.
2. **ES is never backtested**, although H7's falsification names ES. No Acerbi–Szekely test exists.

Fix both before quoting the verdict as evidence about the model rather than about the test design.

---

## Cross-cutting confounders

| Confounder | Affects | Mitigation |
|---|---|---|
| **Multiple comparisons** — 7 hypotheses, 12 models, dozens of DM tests at α=0.05 | H1, H2, H3, H5 | report a family-wise correction or an SPA/MCS test |
| **Garden of forking paths** — H6/H7 tolerances chosen after seeing Phase 5 | H6, H7 | disclose; or pre-register the tolerance |
| **Single asset** — NIFTY 50 only | all | state it; a second index is the obvious robustness check |
| **Single horizon** — h=5 | all | an h=1/h=10 sweep would establish generality |
| **No tuned baselines** | H1, H2, H3 | a tuned HAR-X and tuned LightGBM would make the comparison fairer |
| **Implementation fidelity** — PatchTST head; HAR means-vs-sums | H3, H2 | fix and re-run |
| **Data provenance** — Yahoo, unofficial | all | disclosed in `providers.describe()` |

---

## How to write these up

For each hypothesis, one paragraph with this shape:

> **H1.** We test whether augmenting NIFTY 50 features with Bank NIFTY and India VIX reduces
> five-day-ahead QLIKE. Using LightGBM on 2 869 training days and 498 validation days, the full feature
> set achieved QLIKE −6.2932 versus −6.2251 for NIFTY-only (DM = +2.646, p = 0.0082). We therefore reject
> H₀ at the 5 % level. Because the ablation changes two channels simultaneously, we cannot attribute the
> gain to the banking or the implied-volatility channel individually; a control with permuted
> cross-asset features would be required, and we leave it to future work.

That is the standard: claim, statistic, decision, limitation. Every hypothesis above can be written in
that shape with the numbers already on disk.

---

## Next

[03_LITERATURE_REVIEW.md](03_LITERATURE_REVIEW.md) — the papers behind each hypothesis.
