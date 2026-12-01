# 05 — EXPERIMENTAL DESIGN

The protocol, stated precisely enough that another person could reproduce the project's decisions
without guessing. Where the current implementation deviates, that is marked.

---

## 1. The frozen timeline

| Split | Dates | Rows | Uses |
|---|---|---|---|
| **Train** | 2008-03-28 → 2019-12-31 | 2 869 | fit all parameters, scaler, regime thresholds, conformal (optionally) |
| **Validation** | 2020-01-01 → 2021-12-31 | 498 | model selection, H1/H2/H3/H5 tests, conformal calibration |
| **Test** | 2022-01-03 → 2026-10-23 | 1 187 | H6/H7 only, read **once** |

Why these boundaries:
- **Train includes 2008** so the model sees a genuine crisis.
- **Validation is 2020–2021** so model selection happens on a shock *and* a recovery — the hardest
  realistic regime pair.
- **Test is the post-COVID era**, structurally different (calmer, then a 2025–26 volatility pickup),
  which is exactly what a frozen holdout should be: a different world.

**Honest caveat to state:** the test window ends 2026-10-23 and the project ran in early November 2026.
"Out of sample" therefore means "not used in model selection", not "unknown at design time".

---

## 2. Leakage controls (the non-negotiables)

| Control | Implementation | Verified by |
|---|---|---|
| Features use only $\le t$ information | `shift(k≥0)`, backward `rolling`, `ewm` | `test_leakage_1`, `test_leakage_5` |
| Target uses only $\ge t+1$ | reversed rolling + `shift(-1)` | `test_leakage_2` |
| Scaler fitted on train only | `RobustTrainScaler.fit(X_train)` | `test_leakage_3` |
| Regime thresholds fitted on train only | `RegimeDetector.fit(train_vix)` | manual review |
| Conformal calibration on validation only | `SplitConformalPredictor.calibrate(val)` | by construction |
| Trailing target NaN | last $h$ rows | `test_leakage_4` |
| Model selection on validation only | every `run_*.py` reads `validation_*` | manual review |
| **Split-boundary labels** | ❌ **missing** — last 5 train/val rows leak (F2) | **no test** |
| **Purge / embargo** | ❌ missing | — |

The two missing rows are Priority 0/P1 fixes; see
[../implementation/05_DATA_SPLITTING.md](../implementation/05_DATA_SPLITTING.md) §4.

---

## 3. Estimation protocol

```
for each model:
    fit on (X_train, y_train)                       # y = log-RVOL
    predict on (X_val)  -> variance scale           # via Duan smearing
    evaluate: QLIKE, MSE, MAE/RMSE(vol), floored_count
    DM-test against HAR-RV and against LightGBM
report on validation ONLY
```

Rules:
1. **No model sees test during training or selection.**
2. **Hyper-parameters are not tuned** at all in the current code (audit F12). If you tune, tune on train
   with purged CV — never validation, or H1–H3 lose their meaning.
3. **One seed** (`42`) for everything; deep models are additionally seeded per-network.
4. **Same features, same scaler** for every ML/DL model, so differences are model-driven.

---

## 4. Walk-forward (when you add it)

```
for t in validation_origins:
    train on all data < t - h                # purge
    fit, predict h-step ahead
    record forecast at t
```

Purge length = $h-1$; embargo = $h-1$ (drop the first few evaluation rows so their labels do not overlap
the last training labels).

Cost on this machine: HAR 0.004 s × 498 ≈ 2 s; LightGBM 0.064 s × 498 ≈ 32 s. Affordable. Deep models
are not (11–196 s per fit), which is itself a reportable asymmetry.

---

## 5. Statistical testing protocol

| Test | Use | Setting |
|---|---|---|
| **Diebold–Mariano** | pairwise QLIKE difference | Bartlett/Newey–West, $q=h-1=4$, two-sided |
| Block bootstrap | CI on the mean loss differential | block 20 days, 2 000 resamples |
| Spearman rank | cross-regime ranking similarity | 12 models (weak power — state it) |
| Kupiec POF | VaR unconditional coverage | $\chi^2_1$ |
| Christoffersen CC | VaR independence + joint | $\chi^2_1$, $\chi^2_2$ |
| Acerbi–Szekely | ES adequacy | 📋 not implemented |

**Multiplicity.** Seven hypotheses, 12 models, dozens of DM tests. Either:
- apply Holm–Bonferroni within each hypothesis family, or
- use the Model Confidence Set / SPA test over all 12 models, or
- state plainly: "p-values are unadjusted for multiplicity; a Bonferroni threshold for 12 comparisons
  at α=0.05 is 0.0042, which H2's RF result (0.0020) survives and H2's LightGBM result (0.0207) does
  not."

That last option costs one sentence and is far better than silence.

---

## 6. Resource measurement protocol

Record for every experiment:

| Field | How |
|---|---|
| Wall time (median of ≥5) | `benchmark_callable` |
| Device + dtype | `cuda`/`cpu`, `bfloat16`/`float32` |
| Peak RSS / VRAM | `psutil` / `max_memory_allocated` |
| Git commit + dirty flag | `git rev-parse HEAD`, `git diff --quiet` |
| Data SHA-256 | `compute_sha256` |
| Library versions | `get_environment_info()` (exists, never called — wire it up) |

---

## 7. What counts as a result

Pre-commit to these before running:

| Claim type | Threshold |
|---|---|
| "Model A beats B" | DM p < 0.05 **and** the same sign on a bootstrap CI of the mean difference |
| "Cross-asset information helps" | DM p < 0.05 **and** the permuted-feature control (G1) does not reproduce it |
| "Intervals are calibrated" | empirical coverage within ±2 pp of nominal at all three levels |
| "The GPU helps" | median speedup > 1.2× with non-overlapping IQRs, at equal accuracy |
| "A regime effect exists" | a permutation test on rank inversions, not a non-significant correlation |

Anything weaker is reported as a *descriptive observation*, not a finding. This distinction is what
separates the project's good results (H1, H2) from its weak ones (H5).

---

## 8. Anti-patterns this protocol forbids

| Anti-pattern | Why it is fatal |
|---|---|
| Looking at test, then changing the model | test becomes validation; you lose the holdout |
| Selecting the number of features on test | same |
| Choosing the conformal window $W$ by test coverage | same |
| Reporting only the loss that favours your model | QLIKE and MSE disagree here; report both |
| Comparing CPU-time against GPU-time at different accuracy | not a like-for-like comparison |
| Reporting a single benchmark run | laptops vary 10 % between runs |
| Claiming "significant" without the multiplicity caveat | 12 models × pairwise = expected false positives |

---

## 9. A complete, well-formed experiment (worked example)

**Question:** does adding India VIX alone to LightGBM close H1's gain?

```
Hypothesis H1b: E[L_NIFTY − L_NIFTY+VIX] > 0
Data: train 2008-2019 (2 860 rows after purge), validation 2020-2021 (498)
Model: LightGBM(n_estimators=200, lr=0.03, max_depth=4, num_leaves=15, seed=42)
Features: 44 (no cross_*) vs 58 (44 + 14 VIX/VRP columns)
Target: target_log_rvol_5d; back-transform via Duan smearing
Metric: QLIKE on variance
Test: DM, q=4, two-sided
Control: 14 permuted VIX columns (same count, no information)
Decision: reject H0 if p < 0.05 AND control shows no gain
Report: QLIKE for all three, DM stats, bootstrap CI, n_evaluated, floored_count
```

That template — hypothesis, data, model, features, target, metric, test, **control**, decision rule,
report fields — is the standard every experiment in this project should meet. Most current ones are
missing the *control* and the *n_evaluated*.

---

## 10. Exercises

1. **Write a protocol card.** Take G3 (vol targeting) and fill in §9's template completely before writing
   any code. If you cannot fill the decision rule, the experiment is not designed.
2. **Multiplicity.** With 12 models, how many pairwise comparisons exist? What is the expected number of
   false positives at α=0.05 if all models were identical?
3. **Purge experiment.** Run `run_baselines.py` with and without the 5-row purge. Report the QLIKE delta
   and explain why it is small but non-zero.
4. **Pre-commit a threshold.** Before running G1, write down the QLIKE difference you would consider
   meaningful. Then run it and report honestly whether it cleared your own bar.
5. **Design a negative control.** For any experiment you plan, state what result would *falsify* your
   hypothesis. If nothing could, redesign it.

---

## 11. Next

[06_ABLATION_STUDIES.md](06_ABLATION_STUDIES.md) — the full list of informative ablations.
