# 08 — UPGRADING THE PROJECT

A prioritised remediation and extension roadmap. Every item names the audit finding it closes,
the acceptance criterion, and the test that proves it. Do them **in order**: the P0 items change
what you are allowed to believe about the existing numbers.

Effort is for one person with the repo already running.

---

## Priority summary

| Band | Meaning | Items | Effort |
|---|---|---|---|
| **P0** | Fix before trusting or quoting any number | U1–U3 | ~6 h |
| **P1** | Reliability: results are currently partly fabricated or mislabelled | U4–U10 | ~2 days |
| **P2** | Quality: inference, packaging, spec fidelity | U11–U19 | ~1 week |
| **P3** | Scope the research design implies but does not have | U20–U27 | weeks |
| **P4/P5** | Nice-to-have / speculative | — | — |

---

## P0 — trust

### U1 · Repair the dashboard — closes F1
| | |
|---|---|
| Files | `dashboard/app.py`, `pyproject.toml` |
| Change | Map `process_memory_mb`→`process_ram_rss_mb`, `cuda_available`→`gpu_detected`, `allocated_vram_mb`→`vram_used_mib`; `compute_capability` → `.get(..., "n/a")`; fix `var_backtest_exceedances.png`→`var_backtest_breaches.png`; add `streamlit` to deps |
| Acceptance | `make dashboard` renders all four tabs with the existing `reports/` and `runs/` files |
| Test | `test_dashboard_keys` — every key the app reads exists in the corresponding `get_summary()` |

### U2 · Close the split-boundary label leak — closes F2
| | |
|---|---|
| Files | `features/builder.py::partition_splits`, `tests/test_no_leakage.py` |
| Change | Drop the last `h` rows of every non-final split (or compute targets per split with a 5-row embargo). Forward-fill rules unchanged; features untouched |
| Acceptance | No train/validation row's target uses a return from after that split's end date; row counts become train 2 864, validation 493 |
| Consequence | Headline QLIKE values move slightly. Keep the old tables, label them "pre-embargo", and regenerate |
| Test | `test_labels_stay_inside_split` |

### U3 · Correct the H4 record — closes F3
| | |
|---|---|
| Files | `reports/FINAL_REPORT.md`, `README.md`, `PROGRESS.md`, `AGENTS.md` |
| Change | Replace "H4 (Domain Realism) — CONFIRMED" with: **H4 (foundation models) NOT TESTED — no implementation exists.** Keep the domain-realism discussion as an unnumbered observation |
| Acceptance | Every document agrees with `docs/hypotheses.md`; grep for "H4" finds no contradictory verdict |
| Note | This is a documentation change only. R1/R3 forbid leaving it as-is |

---

## P1 — reliability

### U4 · Make EGARCH forecasts deterministic (F4)
Seed the simulation path in `GarchBaselineModel.predict` (`np.random.seed` or `random_state`),
record the seed, and state in the table that EGARCH numbers are Monte-Carlo estimates with 250
paths. **Test:** two calls with the same seed produce identical arrays.

### U5 · Stop imputing forecasts (F5)
Delete the `fillna(median)` block in `predict`. Return the true index with `NaN` where a 5-step
forecast is unavailable, evaluate on the intersection, and report `n_evaluated` per model.
**Test:** `test_no_silent_imputation`.

### U6 · Declare the real dependencies (F10)
Add `torch`, `onnx`, `onnxruntime` (or `onnxruntime-directml`), `psutil`, `streamlit` to
`pyproject.toml` — probably as an `ml` and a `dash` extra so CPU-only users stay light. Pin
`torch` to a CUDA 13 build in the docs. **Acceptance:** a fresh `uv venv` + `uv pip install -e
".[dev,ml]"` runs `make deep` without manual installs.

### U7 · Probe hardware instead of asserting it (F13)
Parse `Win32_PnPEntity.DeviceID` for the NPU PCI ID; drop the hardcoded `tops = 50` or relabel it
`vendor_nominal_tops`; derive the Zen generation from the CPU model string rather than the
substring `"AI 7"`. **Acceptance:** running the detector on another machine yields different,
correct values — or explicit `null`s.

### U8 · Relabel the NPU claim (F14)
Every place that says "NPU inference" becomes "DirectML ONNX inference (device unverified)".
The 50 TOPS figure becomes "vendor rating, not measured". **Acceptance:** `grep -ri "npu" reports/`
returns no performance claim unsupported by a provider check.

### U9 · One regime definition (F6)
Fit `RegimeDetector` once, persist thresholds to JSON, and load that file in the uncertainty
script and in `predict_live.py`. **Test:** the three call sites produce identical labels on the
validation window.

### U10 · Align deep-model predictions (F7)
Return `len(X)` predictions with leading `NaN` instead of padding with the median. Evaluate on the
intersection and report `n_evaluated`. **Test:** `test_prediction_length_matches_index`.

---

## P2 — quality

### U11 · Redesign the H5 test (F8)
Replace `rho < 0.90` with a permutation null on rank inversion, or per-regime DM tests with a
family-wise correction. State the falsification condition before running.
**Acceptance:** the verdict is derivable from a p-value against a stated null, not a threshold.

### U12 · Interval estimates and multiplicity (F9)
Add a stationary block bootstrap (block ≈ 10–20 days) for the QLIKE difference, and Benjamini–
Hochberg across the 12 pairwise DM tests. Report CIs in every results table.

### U13 · Refresh the version record (F11)
Rewrite `docs/sources.md` from the live probe in
[06_REPRODUCIBILITY.md](06_REPRODUCIBILITY.md) §2. Fix the "55 tests" badge — there are 68.

### U14 · Either wire the configs or delete them (F12)
Options: (a) make `models.yaml` authoritative by passing its values into constructors, (b)
delete the unused keys and say so. Do not leave decorative configuration in place; it is how
someone changes a number and sees no effect.

### U15 · Make HAR actually HAR (F15)
Use realised-variance averages (sums, as in Corsi 2009), `min_periods` equal to the window, and
predict a 5-day **sum** on the same scale as the regressors (divide by 5, or forecast the mean).
State the resulting β comparability. Expect reported QLIKE to move; that is the point.

### U16 · Model fidelity (F16)
PatchTST: channel-independent head (shared per-channel linear, then aggregate). iTransformer: add
per-variate instance normalisation. Train at least one variant with a QLIKE-aligned loss to test
the project's own claim that the loss matters. Remove the import-time
`torch.backends.cuda.matmul.allow_tf32 = True` side effect.

### U17 · Risk metrics that can pass a backtest (F17)
Student-t innovations with a fitted ν, mean estimated rather than assumed zero, and an
Acerbi–Szekely ES backtest (`Z1`, `Z2`) so H7's ES clause is actually tested.

### U18 · Honest conformal claims (F18)
State that coverage is empirical, not guaranteed, for rolling windows on a heteroskedastic series.
Implement ACI (α-updating) and compare. Use `CoverageMode` or delete it.

### U19 · Tests and CI (F19)
Add the ten tests listed in [07_TESTING.md](07_TESTING.md) §2, then a GitHub Actions workflow
running `make check` on push. **Acceptance:** CI green on a clean runner, and a deliberately
reintroduced F5 imputation turns it red.

---

## P3 — capability gaps (F20)

| ID | Capability | Why the design needs it | Minimum credible version |
|---|---|---|---|
| U20 | HMM regimes | H5 is about latent states; rules are a proxy | 3-state Gaussian HMM on $\log r_t^2$, filtered (not smoothed) states, forward pass in log space |
| U21 | Change-point detection | turbulenace onset is the actionable event | CUSUM on standardised returns + BOCPD run-length posterior |
| U22 | Quantile regression | conformal gives intervals; quantile regression gives the conditional distribution directly | LightGBM `objective="quantile"` at 5/50/95, pinball loss |
| U23 | Walk-forward retraining | a single frozen split cannot show parameter stability | expanding window, refit annually, report QLIKE dispersion |
| U24 | Foundation models | pre-registered H4 | Chronos-2 or TimesFM zero-shot on the same origins; check the licence first |
| U25 | SHAP attributions | "which features drive the forecast" is asked of every risk model | `shap.TreeExplainer` on LightGBM, global + one turbulent episode |
| U26 | INT8 quantisation | the ONNX path exists but is FP32 | static QDQ with a 500-row calibration set; report QLIKE drift |
| U27 | ES backtest + volatility targeting | H7 names ES; risk management needs position sizing | Acerbi–Szekely `Z1/Z2`; target 10 % annualised vol, report turnover and drawdown |

---

## Sequencing and dependencies

```
U6 (deps) ──► U19 (CI) ──► everything else stays green
U2 (embargo) ──► regenerate phase 3–5 tables ──► U11, U12 (inference)
U1 (dashboard) needs no predecessor, do it first because it is visible
U9 (regimes) ──► U11 (H5 test) ──► U20 (HMM)
U4 + U5 + U10 ──► then any new result is trustworthy
```

## Definition of done for any item

1. The acceptance criterion is demonstrably met, with the command that shows it.
2. A test exists that fails on the old code.
3. Affected reports are regenerated (never hand-edited).
4. Superseded numbers are labelled, not deleted.
5. `AGENTS.md` and `docs/00_PROJECT_AUDIT.md` are updated so the next reader is not misled.
