# 01 — START HERE

You have ~20 minutes. Read this page, run the four commands in the checklist, and you will
know what the project is, what state it is in, and what to do next.

---

## 1. What this project does

It forecasts **how turbulent the Indian equity market will be over the next five trading days**
— not which way it will go — and it attaches **honest uncertainty bands** to that forecast,
then converts both into **risk numbers** (Value-at-Risk, Expected Shortfall).

| Stage | Concrete output |
|---|---|
| Forecast target | $RV_{t,t+5}=\sum_{i=1}^{5} r_{t+i}^2$ where $r_i=\ln(P_i/P_{i-1})$ on NIFTY 50 |
| Point forecast | 5-day realised variance, and its annualised volatility in % |
| Uncertainty | Split and rolling conformal intervals at 90 / 95 / 99 % |
| Risk | 1-day 95 % / 99 % VaR and ES |
| Condition | an ex-ante regime label (calm / normal / turbulent) |

Inputs: daily OHLCV for NIFTY 50 (`^NSEI`), NIFTY Bank (`^NSEBANK`) and India VIX
(`^INDIAVIX`), 2008-01-01 → 2026-10-30.

---

## 2. The research question

> **Can cross-asset Indian market information, nonlinear models and distribution-free
> uncertainty quantification forecast 5-day realised volatility better than classical
> econometric baselines, out of sample, under a strictly frozen test period?**

Secondary questions: does ML beat HAR/GARCH? do Transformers beat gradient boosting at this
sample size? do model rankings change across volatility regimes? does rolling conformal
calibration hold nominal coverage after a distribution shift? does a Gaussian VaR built on
these forecasts pass regulatory backtests?

The seven pre-registered answers are in [hypotheses.md](hypotheses.md); the measured values
are in [../reports/FINAL_REPORT.md](../reports/FINAL_REPORT.md). One of them (H4) is **not
actually tested** — see the audit, finding F3.

---

## 3. Why this is not "stock price prediction"

| | Price direction | This project |
|---|---|---|
| Target | sign/magnitude of the next return | 5-day realised variance |
| Predictability | near zero out-of-sample (close to a martingale) | strongly persistent (volatility clusters) |
| Loss | accuracy / MSE on a near-unpredictable sign | QLIKE, robust to proxy noise (Patton 2011) |
| Use | trading signal | position sizing, margin, VaR, capital buffers |
| Failure mode | uninformative | over/under-reserving capital |

Volatility is *forecastable* because variance is autocorrelated and mean-reverting, even
though returns are not. That is the entire premise, and it is why the target is variance and
not price.

---

## 4. The components, and how they connect

```
Yahoo  ─► providers.py ─► validation.py ─► alignment.py ─► aligned_daily.parquet
                                                                    │
                                       features/{returns,volatility,cross_asset}.py
                                                                    │
                                              builder.py  (+ targets/realised_volatility.py)
                                                                    │
                                    data/processed/{train,validation,test}_{features,targets}.parquet
                                                                    │
      ┌──────────────┬───────────────┬──────────────┬──────────────┴────────┐
      ▼              ▼               ▼              ▼                       ▼
   har.py        garch.py       ml_models.py   deep_models.py         mlp_onnx.py
   HAR-RV      GARCH/EGARCH/     Ridge/Lasso/    LSTM/PatchTST/      compact MLP →
                 GJR-GARCH        RF/LightGBM     iTransformer       ONNX / DirectML
      └──────────────┴───────────────┴──────────────┴──────────┬───────────┘
                                                               ▼
                                          models/evaluation.py (QLIKE, MSE, MAE, DM test)
                                                               │
                                    runs/*_validation_preds.parquet + reports/tables/*.md
                                                               │
              ┌────────────────────────────────────────────────┼─────────────────────────┐
              ▼                            ▼                   ▼                         ▼
     regimes/detector.py        uncertainty/conformal.py   uncertainty/risk_metrics.py  dashboard/
     calm/normal/turbulent      split + rolling bands       VaR / ES + Kupiec + CC       (broken)
              └────────────────────────────┴───────────────────┴─────────────┬───────────┘
                                                                            ▼
                                                            scripts/predict_live.py (CLI)
                                                            reports/FINAL_REPORT.md
```

Full version with symbols: [03_SYSTEM_ARCHITECTURE.md](03_SYSTEM_ARCHITECTURE.md).

---

## 5. What to learn first (and in what order)

Do **not** start with Transformers. The dependency chain is:

1. **Returns and the target** — [concepts/04_FINANCIAL_TIME_SERIES.md](concepts/04_FINANCIAL_TIME_SERIES.md) §1–6, then read
   `src/indiafints/targets/realised_volatility.py` line by line (it is 90 lines).
2. **Volatility clustering and GARCH** — [concepts/05_VOLATILITY_MODELLING.md](concepts/05_VOLATILITY_MODELLING.md).
   Derive `h_t = ω + αε²_{t-1} + βh_{t-1}` on paper before reading `models/garch.py`.
3. **Why QLIKE** — [concepts/16_FINANCIAL_RISK_MEASUREMENT.md](concepts/16_FINANCIAL_RISK_MEASUREMENT.md) §1 and
   `compute_qlike`. Understand that MSE on a noisy variance proxy ranks models inconsistently.
4. **Why the DM test with q = 4** — `models/evaluation.py::diebold_mariano_test`.
5. **Regularisation and trees** — [concepts/07_MACHINE_LEARNING.md](concepts/07_MACHINE_LEARNING.md).
6. **Conformal prediction** — [concepts/15_CONFORMAL_PREDICTION.md](concepts/15_CONFORMAL_PREDICTION.md).
   This is the most intellectually distinctive part of the project and the easiest to extend.
7. **Deep learning and attention** — only after the above, and only to understand *why they
   lose here* ([concepts/09_TRANSFORMERS_AND_ATTENTION.md](concepts/09_TRANSFORMERS_AND_ATTENTION.md) §7).

A full 12-week plan with checkpoints: [learning/01_LEARNING_ROADMAP.md](learning/01_LEARNING_ROADMAP.md).

---

## 6. Execute the current project

From the repository root, in Git Bash / PowerShell:

```bash
# 0. environment already exists at .venv (Python 3.12). Verify:
.venv/Scripts/python.exe -c "import indiafints, torch; print(indiafints.__version__, torch.__version__)"

# 1. tests (68 functions, ~20 s)
uv run pytest tests/ -q

# 2. rebuild features from the existing aligned panel (fast, 8.7 ms of compute)
uv run python scripts/build_features.py

# 3. baselines -> reports/tables/phase3_baseline_results.md
uv run python scripts/run_baselines.py

# 4. tree/linear ML -> reports/tables/phase4_*.md
uv run python scripts/run_ml_experiments.py

# 5. deep sequence models (GPU, ~1 min) -> reports/tables/phase5_deep_results.md
uv run python scripts/run_deep_experiments.py

# 6. regimes -> reports/tables/phase6_regime_results.md
uv run python scripts/run_regime_experiments.py

# 7. conformal + VaR backtest -> reports/tables/phase7_*.md
uv run python scripts/run_uncertainty_experiments.py

# 8. live CLI for the latest session
uv run python scripts/predict_live.py
```

Order matters: step 6 reads the parquet outputs of steps 3–5; step 7 reads those of 3–5 too.

**`make dashboard` will fail.** Streamlit is not installed and `dashboard/app.py` has three
`KeyError` bugs. See [implementation/14_DASHBOARD.md](implementation/14_DASHBOARD.md).

Full command reference with arguments and failure modes:
[operations/01_COMMAND_REFERENCE.md](operations/01_COMMAND_REFERENCE.md).

---

## 7. First-day checklist

- [ ] `git status` is clean and you are on `opt/hardware-acceleration`.
- [ ] `uv run pytest tests/ -q` → **68 passed** (not 55; the README badge is stale).
- [ ] Open [00_PROJECT_AUDIT.md](00_PROJECT_AUDIT.md) and read findings **F1, F2, F3** — they
      change how you should read `reports/FINAL_REPORT.md`.
- [ ] Run `uv run python scripts/run_baselines.py`; confirm the QLIKE ordering matches
      `reports/tables/phase3_baseline_results.md` (EGARCH may differ slightly — unseeded simulation, F4).
- [ ] Run `uv run python scripts/predict_live.py`; check the date is 2026-10-23 and that the
      three interval widths are increasing.
- [ ] Print the 65 feature names: `python -c "import pandas as pd;print(list(pd.read_parquet('data/processed/train_features_raw.parquet').columns))"`.
      Match them to [implementation/03_FEATURE_ENGINEERING.md](implementation/03_FEATURE_ENGINEERING.md).
- [ ] Sketch the 5-day target timeline on paper (origin t, returns t+1..t+5, last 5 rows NaN).
- [ ] Read `AGENTS.md` rules R4 and R5 and write, in your own words, what they forbid.
- [ ] Note the hardware you actually have: 8 physical / 16 logical cores, 16 GB RAM, 8 GB
      RTX 5060 (CC 12.0), XDNA NPU present but **not** exercised by any code path.

---

## 8. Next development milestone

**Milestone M1 — "make the claims true" (≈ 1 week).** Do this before any new model.

1. Fix the split-boundary leak (F2): purge the last 5 rows of each non-final split, add a test
   that asserts `max(target window end) ≤ split end` per split. Re-run Phases 3–7 and diff the
   tables. Expected effect: small (≤ 5 rows), possibly invisible — but now defensible.
2. Fix the EGARCH determinism (F4): seed the simulation, re-run, record the seed.
3. Fix the dashboard (F1) *or* delete it and replace it with a static HTML report. Do not leave
   `make dashboard` broken.
4. Correct H4 in `README.md`, `PROGRESS.md`, `reports/FINAL_REPORT.md` to "not tested", or run
   the experiment in [implementation/09_FOUNDATION_MODELS.md](implementation/09_FOUNDATION_MODELS.md).
5. Add `torch`, `onnx`, `onnxruntime`, `psutil`, `streamlit` to `pyproject.toml` (F10).

Only then M2 — walk-forward retraining and a real ES backtest, which are the two changes most
likely to alter the published conclusions.

Prioritised, step-by-step: [operations/08_UPGRADING_THE_PROJECT.md](operations/08_UPGRADING_THE_PROJECT.md).

---

## 9. Three things that will trip you up

1. **`reports/FINAL_REPORT.md` calls the project complete.** It is complete in the sense of
   "all planned phases were executed", not "all claims are sound". The audit lists what is not.
2. **The GPU does not help the LSTM** (0.91× vs CPU). That is a real measurement, not a
   misconfiguration: the model is too small. Do not spend a day "fixing" it.
3. **"NPU benchmark" in this repo means DirectML.** The Vitis AI execution provider is not
   installed. Any statement that the NPU ran a kernel is unverified (F14).
