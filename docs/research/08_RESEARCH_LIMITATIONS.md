# 08 — RESEARCH LIMITATIONS

The complete list, organised by category. Each entry states the limitation, why it matters, and what it
would take to fix. Nothing here is softened.

---

## 1. Data limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| D1 | **Close-to-close proxy only.** No intraday data, so "realised variance" is $\sum r^2$ from one price per day, not the 5-minute estimator of Andersen et al. (2003). | The proxy is 5–20× noisier than a true RV. That noise is why Patton-robust losses are mandatory, and it caps achievable $R^2$. | NSE 1-minute data (paid/proprietary), or a free intraday source if one exists `[verify]` |
| D2 | **Yahoo Finance, unofficial.** `providers.describe()` reports `is_official: False`. | Adjusted closes and holiday calendars can differ from NSE bhavcopy; splits/dividends are handled heuristically. | NSE bhavcopy files; document the reconciliation |
| D3 | **Three instruments only.** NIFTY 50, NIFTY Bank, India VIX. | Cross-asset conclusions are limited to these channels; no FX, no global risk factors, no rates. | Add USDINR, US VIX, 10-year G-Sec |
| D4 | **Single asset.** Only NIFTY 50 is forecast. | Every conclusion could be index-specific. NIFTY Bank has a very different volatility profile. | Repeat on `^NSEBANK` and 2–3 large single names |
| D5 | **18 years, one market.** | A single country's history cannot separate "volatility dynamics" from "Indian market structure". | Cross-market comparison |
| D6 | **47 missing VIX days**, forward-filled ≤3 days. | Filled *levels* are fabricated values in `cross_vix_level`. | Use the `*_is_stale` flag as a feature, or exclude |
| D7 | **No survivorship issue** (indices, not stocks) — a genuine strength worth stating. | — | — |

---

## 2. Temporal limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| T1 | **Test window is "held out", not "unseen".** The data ends 2026-10-23 and the project ran 2026-11-04. | Standard practice, but the distinction must be stated. | Say it explicitly in the paper |
| T2 | **Single fixed split, no walk-forward.** | Results reflect one estimation; a monthly-retrained model may rank differently. | Expanding-window re-estimation (cheap for HAR/LightGBM) |
| T3 | **5-row boundary leak** (F2). | 5/2 869 train and 5/498 validation labels cross into the next period. Negligible statistically, fatal to the "leak-free" claim. | 5-line purge + a containment test |
| T4 | **No purge/embargo elsewhere.** | Overlapping targets make adjacent rows dependent even inside a split. | Embargo at every boundary |
| T5 | **2022–2026 contains no GFC-scale event.** | Risk-model conclusions rest on a relatively calm, then moderate-volatility period. | Block-bootstrap stress paths (G10) |
| T6 | **Regime shift between calibration and test.** | The direct cause of H7's over-coverage and of split-conformal's under-coverage. | Change-point-triggered recalibration (G2) |

---

## 3. Model limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| M1 | **HAR uses means, not Corsi's sums**, with `min_periods=1`. | Fitted $\beta$'s are not comparable to published HAR coefficients; the first 21 rows use short windows (F15). | `min_periods=22` + sums; re-estimate |
| M2 | **PatchTST head is channel-mixing**, not channel-independent (F16). | The reported H3 result tests a different model from the paper's. | Per-patch `Linear(d_model→1)`, sum over patches and channels |
| M3 | **No early stopping, no LR schedule, 25 fixed epochs.** | Transformers are the most sensitive to this; the LSTM may overfit or underfit unpredictably. | Validation-loss monitoring, patience 5 |
| M4 | **No hyper-parameter tuning anywhere.** `configs/models.yaml` grids are never read (F12). | The comparison is between *untuned* models, which is fair but not competitive, and leaves 0.02–0.05 QLIKE unclaimed. | Purged CV on train |
| M5 | **GJR-GARCH implemented but never reported.** | The leverage effect — the defining stylised fact — is absent from the baseline set. | 3 lines in `run_baselines.py` |
| M6 | **No HAR-X / LHAR / HARQ.** | A 4-regressor linear model might match the 65-feature GBDT, which would reframe H2 entirely. | OLS additions (G9) |
| M7 | **No TCN or GRU**, though the narrative mentions them. | The deep-model comparison is incomplete. | ~40 lines each |
| M8 | **No foundation models.** H4 untested. | The single largest gap between claim and evidence. | See `implementation/09` |
| M9 | **No HMM / change-point models.** | Regime work is a threshold rule, not the latent-state literature it cites. | See `concepts/12`, `13` |

---

## 4. Evaluation limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| E1 | **No multiplicity control** across 7 hypotheses and 12 models (F9). | Expected false positives ≈3 at α=0.05. | Bonferroni note; MCS |
| E2 | **No confidence intervals** on QLIKE differences. | p-values without magnitudes are half a result. | Block bootstrap |
| E3 | **Fabricated predictions enter evaluation** — median-fill in GARCH (F5) and 29 padded rows in deep models (F7). | 5.8 % of the validation set for deep models is not a forecast. | Return `NaN`, evaluate on the intersection, report `n_evaluated` |
| E4 | **`floored_count` computed but never reported.** | Hides positivity-floor hits, a modelling warning. | Print it |
| E5 | **Coverage reported without width.** | "Wide intervals cover" is unfalsifiable. | Winkler interval score |
| E6 | **No CRPS, no PIT.** | Cannot diagnose calibration shape. | ~30 lines |
| E7 | **ES never backtested** although H7 names it. | Half of H7 is untested. | Acerbi–Szekely |
| E8 | **Overlapping-origin VaR backtest** inflates independence rejections. | The $LR_{IND}$ rejection is partly an artefact. | Subsample every 5th day |
| E9 | **H5 verdict is not a test** (F8). | Non-significance read as support. | Permutation test |
| E10 | **No decision-theoretic evaluation.** | QLIKE differences are not dollars. | Volatility targeting (G3) |

---

## 5. Uncertainty limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| U1 | **Conformal guarantees do not apply** (exchangeability violated) (F18). | 90.1 % is an observation, not a bound. | Say so; ACI for a real online guarantee |
| U2 | **±5 pp tolerance** accepts 85 % coverage for a 90 % claim. | The pass criterion is too loose to be informative. | ±2 pp |
| U3 | **No ACI, no Mondrian.** | Missing the one method with a drift guarantee and per-regime coverage. | ~30 lines each |
| U4 | **No quantile regression baseline.** | No parametric comparator for interval width. | `statsmodels.QuantReg` |
| U5 | **Three different regime definitions** across phases (F6). | "Turbulent" means different populations in Phase 6, Phase 7 and live. | One persisted detector |
| U6 | **`CoverageMode` is dead code.** | Minor, but it suggests abandoned refactoring. | Delete or use |

---

## 6. Computational limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| C1 | **No walk-forward for deep models.** | 11–196 s per fit × 498 origins is infeasible without checkpointing. | Rolling retrain every 21 days |
| C2 | **GPU idle-bound at batch 32** (≤242 MiB VRAM of 8 150). | The 5060 is not being used to capacity. | Bigger models or bigger batches — but neither helps accuracy at this sample size |
| C3 | **LSTM slower on GPU** (0.91×). | Auto device selection is wrong for that architecture. | Architecture-aware routing |
| C4 | **No NPU path** (Vitis AI EP absent). | The hardware aisle is unexplored. | See `hardware/04` |
| C5 | **`RandomForestRegressor(n_jobs=-1)`** oversubscribes 16 threads on 8 cores. | Measurably slower. | `n_jobs=8` |
| C6 | **No reproducible-run manifests.** | `get_environment_info()` exists and is never called (F12). | ~30 lines |

---

## 7. Software limitations

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| S1 | **Dashboard is broken** (F1). | The first thing a reader tries fails. | 6 lines + a smoke test |
| S2 | **`pyproject.toml` omits runtime dependencies** — torch, onnx, onnxruntime, psutil, streamlit (F10). | A clean install cannot run Phase 5, ONNX or the dashboard. | Declare them; split dev/dashboard extras |
| S3 | **EGARCH is non-deterministic** (F4). | Reported numbers vary between runs. | Seed the RNG |
| S4 | **Hardware detector types values** rather than reading them (F13). | The hardware report contains unmeasured numbers. | Parse PnP/PCI |
| S5 | **"NPU" benchmarks measure DirectML** (F14). | A mislabelled result. | Relabel; state the block |
| S6 | **Device-drift in `docs/sources.md`** — torch/numpy/pandas/scipy/statsmodels all stale (F11). | Reproducibility claims are undermined. | Regenerate the file |
| S7 | **No CI workflow.** | Nothing prevents regressions. | A GitHub Action running pytest |
| S8 | **68 tests, no coverage measurement** despite `pytest-cov` being declared. | Unknown untested surface. | `--cov=indiafints --cov-report=term-missing` |

---

## 8. Reporting limitations

| # | Limitation | Fix |
|---|---|---|
| R1 | "H4 CONFIRMED" for an untested hypothesis | Correct the text (audit F3) |
| R2 | "55 tests" in the README, 68 exist | Update |
| R3 | Subset labels say 44/52 features, tables print 50/59 | Derive from `len(cols)` |
| R4 | Three regime definitions in three places | Persist one detector |
| R5 | NPU claims in prose, DirectML in the code | Relabel |

---

## 9. What is genuinely *not* a limitation

Worth stating, because over-apologising is also a distortion:

- **The leakage controls on features and targets are solid.** Five adversarial tests, all passing.
- **The loss function is the right one** (Patton-robust), and the DM test is correctly specified for
  overlapping horizons.
- **The conformal implementation is faithful** to Lei et al., including the finite-sample correction.
- **The hardware measurements are real**, including the ones that show no improvement.
- **The audit trail exists** — 21 design decisions, 7 pre-registered hypotheses, per-phase theory notes.

This is a well-instrumented project with a few real defects. That is a much better position than the
reverse.

---

## 10. The five limitations that matter most

If you fix nothing else:

1. **H4's claim** (F3) — an integrity issue, one paragraph to fix.
2. **The boundary leak** (F2) — one line plus a test.
3. **Fabricated predictions in evaluation** (F5, F7) — ~10 lines each.
4. **The PatchTST head** (F16) — two hours, and it changes what H3 means.
5. **The dashboard** (F1) — six lines and a smoke test.

Everything else is enhancement. Those five are about whether the reported numbers mean what they say.

---

## 11. Next

[09_FUTURE_RESEARCH.md](09_FUTURE_RESEARCH.md) — where this goes next, prioritised.
