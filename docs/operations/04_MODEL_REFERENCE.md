# 04 — MODEL REFERENCE

Consolidated table of every model that produced a number, where it lives, what it predicts and
where its result is recorded. All QLIKE values are copied from `reports/tables/*.md` (R6); none
are re-derived here.

**Common protocol.** Train 2008-03-28 → 2019-12-31 (2 869 rows, 65 features). Select on validation
2020-01-01 → 2021-12-31 (498 rows). Test 2022-01-03 → 2026-10-23 (1 187 rows) read only in Phase 7.
Metric: QLIKE on 5-day realised variance (lower is better; values are negative because the mean
includes the constant −1). DM test with Newey–West lag 4; positive statistic means the first model
is **worse**.

---

## 1. Econometric baselines (Phase 3)

| Model | Class | Target scale | Fitted by | Deterministic? |
|---|---|---|---|---|
| HAR-RV (variance) | `HarRvModel(mode="variance")` | $RV$ | OLS via statsmodels | ✅ |
| Log-HAR (smearing) | `HarRvModel(mode="log")` | $\ln RV$ + Duan smearing | OLS | ✅ |
| GARCH(1,1)-t | `GarchBaselineModel(kind="garch")` | daily variance, aggregated to 5 days analytically | `arch` MLE | ✅ |
| EGARCH(1,1)-t | `GarchBaselineModel(kind="egarch")` | 5-day sum via **250 simulated paths** | `arch` MLE | ❌ unseeded (F4) |
| GJR-GARCH(1,1,1) | `GJRGarchModel` | as GARCH | `arch` MLE | ✅ — but **no experiment script uses it** |

| Model | QLIKE | MSE (×1e-6) | Vol MAE (% ann) | DM vs HAR (stat, p) |
|---|---|---|---|---|
| **HAR-RV (Variance)** | **−6.2139** | 8.14 | 7.85 % | — |
| Log-HAR (Smearing) | −6.1556 | 8.66 | 7.65 % | +1.106, 0.2686 |
| GARCH(1,1)-t | −6.1953 | 8.59 | 7.96 % | +0.977, 0.3284 |
| EGARCH(1,1)-t | −6.1446 | 9.02 | 7.84 % | +1.594, 0.1110 |

None of the alternatives beats HAR significantly on validation. HAR-RV is therefore the reference
model everywhere else.

---

## 2. Feature-based ML (Phase 4)

All models regress on `target_log_rvol_5d` and are back-transformed with the Duan smearing factor
computed from training residuals.

| Model | Class | Hyper-parameters as run | Notes |
|---|---|---|---|
| Ridge | `LinearVolatilityModel(kind="ridge")` | `alpha=1.0` | literal, grid unused (F12) |
| Lasso | `LinearVolatilityModel(kind="lasso")` | `alpha=0.01` | |
| ElasticNet | `LinearVolatilityModel(kind="elasticnet")` | `alpha=0.01`, `l1_ratio` default | |
| Random Forest | `TreeVolatilityModel(kind="random_forest")` | 200 trees, `random_state=42`, `n_jobs=-1` | `n_jobs=-1` causes thread contention with the 8-thread policy |
| LightGBM | `TreeVolatilityModel(kind="lightgbm")` | 200 trees, lr 0.03, depth 4, 15 leaves, subsample 0.8 | best overall on validation |

| Model | QLIKE | MSE (×1e-6) | Vol MAE | DM vs HAR (stat, p) |
|---|---|---|---|---|
| HAR-RV [baseline] | −6.2139 | 8.14 | 7.85 % | — |
| Ridge (α=1.0) | −6.1882 | 5.82 | 6.84 % | −0.335, 0.7375 |
| Lasso (α=0.01) | −6.2843 | 13.41 | 6.43 % | +1.535, 0.1249 |
| ElasticNet (α=0.01) | −6.2721 | 10.01 | 6.18 % | +1.058, 0.2899 |
| **Random Forest (200)** | **−6.3134** | 4.83 | 5.97 % | **+3.085, 0.0020** |
| **LightGBM (full)** | **−6.2932** | 6.94 | 5.95 % | **+2.313, 0.0207** |

DM sign here is reported as "vs HAR" with positive meaning the ML model is worse in the raw loss
differential used by the table; the *verdict* in `PROGRESS.md` (RF and LightGBM beat HAR) rests on
the same statistic. Read the sign convention in `models/evaluation.py` before quoting it — the
convention is stated once, in
[../research/07_STATISTICAL_INFERENCE.md](../research/07_STATISTICAL_INFERENCE.md) §2.

### H1 feature ablation

| Feature set | Columns | QLIKE | MSE (×1e-6) | Vol MAE |
|---|---|---|---|---|
| NIFTY only | 44 (reported 50) | −6.2251 | 5.18 | 6.21 % |
| NIFTY + Bank | 52 (reported 59) | −6.2345 | 6.58 | 6.18 % |
| Full multivariate | 65 | −6.2932 | 6.94 | 5.95 % |

DM between NIFTY-only and full = **+2.646, p = 0.0082** → H1 supported.

---

## 3. Deep sequence models (Phase 5)

Common: 30-day lookback, 25 epochs, Adam, `MSELoss` on log-RVOL, gradient clipping, seed 42,
BF16 autocast on CC ≥ 8.

| Model | Class | Architecture as implemented | Fidelity caveat |
|---|---|---|---|
| LSTM | `LSTMVolatilityNet` | 2 layers, hidden 48 | faithful |
| PatchTST | `PatchTSTVolatilityNet` | patch embedding + transformer encoder, **flattened channel-mixing head** | not the paper's channel-independent head (F16) |
| iTransformer | `iTransformerVolatilityNet` | per-variate embedding `Linear(lookback→d_model)`, attention across variates | omits per-variate instance norm (F16) |

| Model | QLIKE | MSE (×1e-6) | Vol MAE | DM vs LightGBM (stat, p) |
|---|---|---|---|---|
| HAR-RV | −6.2139 | 8.14 | 7.85 % | +2.313, 0.0207 |
| **LightGBM** | **−6.2932** | 6.94 | 5.95 % | — |
| LSTM | −6.3117 | 7.78 | 6.34 % | −0.555, 0.5789 |
| PatchTST | −6.1456 | 12.02 | 8.45 % | +2.548, 0.0108 |
| iTransformer | −6.0645 | 8.45 | 7.59 % | +2.196, 0.0281 |

H3 supported: no sequence model significantly beats LightGBM on ~2.9 k daily rows; two are
significantly worse.

---

## 4. Regime ranking (Phase 6)

Ex-ante thresholds from **train-period** India VIX quantiles: calm < 15.90, normal 15.90–21.03,
turbulent ≥ 21.03 **or** 20-day drawdown < −10 %.

| Regime | n | Best | Worst |
|---|---|---|---|
| Calm | 115 | Random Forest (−7.3383) | Log-HAR (−7.0654) |
| Normal | 172 | LSTM (−6.5446) | GARCH (−6.4656) |
| Turbulent | 211 | LSTM (−5.5875) | iTransformer (−5.0767) |

Spearman ρ between calm and turbulent ranks = **+0.385, p = 0.2170**. Reported as H5 "supported";
the audit (F8) argues this is not a valid test of the stated hypothesis — a non-significant rank
correlation is being read as evidence *for* rank change.

Note the regime QLIKE levels (−7.3 calm, −5.1 turbulent) are far apart, so cross-regime
comparisons of absolute QLIKE are meaningless; only within-regime ranks are comparable.

---

## 5. Uncertainty and risk (Phase 7, **test period**)

### Conformal intervals on HAR-RV, 1 187 test days

| Nominal | Split coverage | Rolling coverage | Calm | Normal | Turbulent | q_split |
|---|---|---|---|---|---|---|
| 90 % | 86.2 % | 90.1 % | 89.4 % | 92.2 % | 90.7 % | 0.8177 |
| 95 % | 92.2 % | 95.0 % | 95.0 % | 95.5 % | 93.8 % | 0.9898 |
| 99 % | 98.9 % | 99.4 % | 99.8 % | 98.5 % | 99.0 % | 1.5508 |

Rolling (W = 252) is the reported procedure. Split coverage at 90 % (86.2 %) is **inside** the
repo's own ±5 pp "failure" band but is under-coverage, i.e. the split method is not reliable here.

### VaR backtest

| Level | n | Violations | Empirical | Nominal | LR_POF | p | LR_CC | p |
|---|---|---|---|---|---|---|---|---|
| 95 % | 1 187 | 20 | 1.685 % | 5 % | 36.549 | 0.0000 | 37.235 | 0.0000 |
| 99 % | 1 187 | 4 | 0.337 % | 1 % | 7.091 | 0.0077 | 7.118 | 0.0285 |

Both reject, in the **conservative** direction. Gaussian zero-mean VaR built from $RV/5$ is not a
calibrated tail model (F17); ES is computed but never backtested.

---

## 6. ONNX artefacts

| Artefact | Path | Purpose | Verified |
|---|---|---|---|
| Compact volatility MLP | `models/checkpoints/mlp_volatility.onnx` | CPU/DirectML inference benchmark | ✅ numerical parity with PyTorch on validation (QLIKE −6.2746 for both EPs) |

No classical model (HAR/GARCH/ML) is exported. There is no INT8 or FP16 quantised model.

---

## 7. Which model should you actually use

| Task | Use | Why |
|---|---|---|
| Point forecast of 5-day RV, minimal code | HAR-RV (variance) | deterministic, 4 ms, best econometric QLIKE |
| Best validation accuracy | Random Forest (200) or LightGBM | both beat HAR at p < 0.05 |
| Interval forecast | HAR-RV + **rolling** conformal | only procedure with ≈ nominal coverage |
| Tail risk | nothing here | Gaussian VaR rejected in both directions of interest; ES untested |
| Live CLI | `scripts/predict_live.py` | but it hardcodes HAR-RV, not the best model |
