# 06 — ABLATION STUDIES

An ablation removes or perturbs one thing and measures what happens. The purpose is to establish **which
component is responsible** for a result — the question the project's H1 ablation only partly answers.

Each entry states: what it isolates, the exact configuration change, the cost, and what conclusion it
would support.

---

## 1. Already done: H1 feature-block ablation

| Feature set | n | QLIKE |
|---|---|---|
| NIFTY only | 44 | −6.2251 |
| NIFTY + Bank | 52 | −6.2345 |
| Full multivariate | 65 | −6.2932 |

DM (44 vs 65) = +2.646, p = 0.0082.

**What it establishes:** more cross-asset information improves QLIKE.
**What it does not:** which channel, or whether it is information at all versus capacity.

---

## 2. A1 — Channel attribution (the control that is missing)

| Variant | Features | Isolates |
|---|---|---|
| a) NIFTY only | 44 | baseline |
| b) + Bank block | 52 | banking channel |
| c) + VIX block | 58 | implied-vol channel |
| d) + **permuted** cross-asset (21 cols) | 65 | **capacity, not information** |

**Decision rule:** if (d) ≈ (c), the H1 gain is a feature-count artefact. If (c) ≈ (65) and (b) ≈ (44),
the implied-vol channel carries everything.

**Cost:** 4 LightGBM fits, ~2 minutes. **Priority: highest** — it determines whether H1 means what it
claims.

---

## 3. A2 — Feature-group ablation (leave one block out)

Drop one whole block at a time from the 65:

| Removed | n | Tests |
|---|---|---|
| Return block | 40 | is the return history necessary given the volatility block? |
| Volatility block | 40 | is the vol block doing all the work (expected yes)? |
| Cross-asset block | 44 | = the H1 baseline |
| Redundant `vol_roll_ann_*` | 60 | are 5 duplicated columns costing anything? |

**Expected:** the volatility block dominates, and dropping the ann-scaled duplicates changes nothing —
which would justify deleting them and simplify the model.

---

## 4. A3 — India VIX in isolation

Single-feature and two-feature models:

| Model | Features | Purpose |
|---|---|---|
| VIX level only | 1 | how much of $RV_{t,t+5}$ is explained by implied vol alone? |
| VIX + trailing RV 20d | 2 | the classic VRP pair |
| `cross_vrp_spread_20d` only | 1 | is the *premium* better than the level? |

**Expected:** a 1-feature VIX model achieving QLIKE ≈ −6.1 to −6.2 would show that most of the
predictability in a 65-feature model is one variable — a humbling and important result.

---

## 5. A4 — HAR specification ablations

| Variant | Change | Tests |
|---|---|---|
| HAR as implemented | means, `min_periods=1` | current baseline |
| HAR with `min_periods=22` | drop the first 21 rows from each window | does the partial-window artefact matter? (F15) |
| HAR with **sums** not means | Corsi's actual specification | is the scale mismatch consequential? |
| Log-HAR vs variance HAR | already reported | −6.1556 vs −6.2139 |
| **HAR-X** (+ `cross_vix_level`) | 4 regressors | does a linear model recover H1? |
| **LHAR** (+ negative return term) | leverage | does asymmetry beat cross-asset info? |
| **HARQ** (HAR + RV measurement error) | Patton/Sheppard style | does exploiting the error help? |

**The critical pair is HAR-X and LHAR.** If a 4-regressor HAR matches a 65-feature LightGBM, the
project's ML story collapses to "we could have used a better linear model" — which is a *better* paper
than an overstated one.

**Cost:** 7 OLS fits, minutes. **Priority: high.**

---

## 6. A5 — Context length and lookback (deep models)

| Lookback | Tokens (patch 6, stride 3) | Tests |
|---|---|---|
| 15 | 4 | too short? |
| 30 | 9 | current |
| 60 | 19 | does more history help at equal parameters? |
| 120 | 39 | where attention should start to pay off |

Hold everything else fixed (d_model, layers, epochs). **This is the single most informative deep-learning
ablation available**, because it tests the mechanistic claim in
[../concepts/09](../concepts/09_TRANSFORMERS_AND_ATTENTION.md) §10: attention needs long context to be
worth its cost.

**Cost:** 4 trainings × 3 architectures. On GPU ~4 minutes; on CPU ~20 minutes.

---

## 7. A6 — Architecture fidelity

| Variant | Change | Tests |
|---|---|---|
| PatchTST as implemented | channel-mixing head | current result (−6.1456) |
| PatchTST **channel-independent** | per-patch `Linear(d_model→1)`, sum over patches, sum over channels | is the paper's model better here? |
| iTransformer + instance norm | add per-variate normalisation | does the paper's preprocessing matter? |
| LSTM 1 layer vs 2 | capacity | is depth needed at 2.8 k samples? |
| LSTM hidden 24 vs 48 vs 96 | capacity | where is the overfitting cliff? |

**A6 is Priority 1** because the current H3 verdict rests on an implementation that is not the published
architecture.

---

## 8. A7 — Precision and device

| Variant | Change | Measures |
|---|---|---|
| CPU FP32 | baseline | time, QLIKE |
| GPU FP32 | no AMP | time, QLIKE, VRAM |
| GPU BF16 | current | speedup, QLIKE drift |
| GPU TF32 only | AMP off, TF32 on | speedup, drift |
| ONNX CPU EP | export + run | latency, QLIKE |
| ONNX DirectML | export + run | latency, QLIKE (measured: 1.713 ms vs 0.085 ms) |
| ONNX INT8 | quantise | error distribution, QLIKE by regime |
| ONNX NPU | — | **blocked** (no Vitis AI EP) |

**What this establishes:** that the reported speedups are real, that BF16 costs nothing in accuracy, and
that acceleration does not help tiny models. The *negative* results are the valuable ones.

---

## 9. A8 — Uncertainty ablations

| Variant | Change | Tests |
|---|---|---|
| Split conformal | static calibration | current: 86.2 % at 90 % |
| Rolling W=126 | shorter window | adaptivity vs noise |
| Rolling W=252 | current | 90.1 % |
| Rolling W=504 | longer window | is 252 days well chosen, or lucky? |
| **ACI** | online $\alpha$ update | does it beat rolling? |
| **Mondrian** | per-regime quantiles | per-regime coverage by construction |
| **Change-point reset** | clear buffer on CUSUM alarm | does break-awareness help? |

**The W-sweep is the cheapest and most necessary**: if coverage is 90.1 % at W=252 but 84 % at W=126 and
86 % at W=504, then 252 was chosen by looking at the answer, which is a garden-of-forking-paths problem.

**Report width, not just coverage.** Otherwise "wide intervals cover" wins every time.

---

## 10. A9 — Regime definitions

| Definition | Source | Tests |
|---|---|---|
| VIX terciles only | Phase 7 | baseline |
| VIX terciles + drawdown | `RegimeDetector` | does the drawdown condition change the population? |
| VIX quartiles | — | sensitivity to the cut points |
| HMM filtered probabilities (K=3) | proposed | does a latent state beat a threshold? |

**What this establishes:** whether the Phase 6 finding survives a reasonable change in definition. If
the rank inversion disappears when you change the cut points, H5 was an artefact.

---

## 11. A10 — Horizon

| Horizon | Target | DM lag | Tests |
|---|---|---|---|
| 1 | $r_{t+1}^2$ | 0 | is ML better at short horizons? |
| 5 | current | 4 | — |
| 10 | $\sum_{1}^{10}r^2$ | 9 | does the advantage grow with horizon? |
| 22 | $\sum_{1}^{22}r^2$ | 21 | monthly |

**Expectation:** the ML advantage should *grow* with horizon (more aggregation = more signal, less noise).
If it shrinks, something is wrong with the story.

---

## 12. Ablation priority table

| ID | Ablation | Cost | Value | Priority |
|---|---|---|---|---|
| A1 | Channel attribution + permuted control | 2 min | **critical** | **P0** |
| A6 | PatchTST channel independence | 2 h | **critical** | **P0** |
| A4 | HAR-X / LHAR challenge | 30 min | very high | P1 |
| A8 | Conformal W-sweep + width | 1 h | very high | P1 |
| A5 | Context length | 20 min CPU | high | P1 |
| A2 | Feature-block leave-one-out | 10 min | high | P2 |
| A3 | VIX in isolation | 5 min | high | P2 |
| A10 | Horizon sweep | 1 day | high | P2 |
| A9 | Regime definition sensitivity | 2 h | medium | P2 |
| A7 | Precision/device (mostly done) | 2 h | medium | P3 |

Complete A1, A6, A4, A8 and A5 — about **half a day** — and the project's conclusions become
substantially more defensible than they are today.

---

## 13. How to report an ablation

One table, always with these columns:

| Variant | n features | QLIKE | ΔQLIKE vs base | DM p vs base | n_evaluated |
|---|---|---|---|---|---|

Rules:
1. Always include the baseline row.
2. Always include `n_evaluated` — if it differs between rows, the comparison is compromised.
3. Report the DM p against the **baseline**, not against the previous row.
4. If you ran the ablation after seeing the main result, say so.

---

## 14. Exercises

1. **Run A1.** Four LightGBM fits including the permuted control. Report all four QLIKE values and the DM
   tests. Does H1 survive?
2. **Run A4's HAR-X.** Add `cross_vix_level` to `HarRvModel` and report QLIKE and DM vs HAR-RV. How much
   of H2's advantage does a linear model recover?
3. **Run A6.** Implement the channel-independent PatchTST head, retrain, and report QLIKE. Does H3 change?
4. **Run A8's W-sweep.** Report coverage at W ∈ {126, 252, 504} at all three levels. Is 252 defensible?
5. **Design your own.** Pick one component of the pipeline that has *not* been ablated and design the
   experiment, including the control.

---

## 15. Next

[07_STATISTICAL_INFERENCE.md](07_STATISTICAL_INFERENCE.md) — getting the statistics right.
