# 11 — UNCERTAINTY AND CALIBRATION

> **Status: ✅ Implemented and verified.** `src/indiafints/uncertainty/conformal.py`
> (`SplitConformalPredictor`, `RollingConformalPredictor`, `coverage_by_regime`) and
> `scripts/run_uncertainty_experiments.py`. This is the project's strongest empirical contribution —
> and the one whose *claims* are overstated (audit F18).

---

## 1. Results (test, 2022-01-03 → 2026-10-23, 1 187 days)

| Nominal | Split | Rolling (W=252) | Calm | Normal | Turbulent | `q_split` |
|---|---|---|---|---|---|---|
| 90 % | 86.2 % | **90.1 %** | 89.4 % | 92.2 % | 90.7 % | 0.8177 |
| 95 % | 92.2 % | **95.0 %** | 95.0 % | 95.5 % | 93.8 % | 0.9898 |
| 99 % | 98.9 % | **99.4 %** | 99.8 % | 98.5 % | 99.0 % | 1.5508 |

Source: `reports/tables/phase7_conformal_coverage.md`. Calibrated on validation (2020–2021),
evaluated on the frozen test set.

**The `q_split` values are the half-widths on the log-RVOL scale.** 0.8177 means the band is
$\hat y \pm 0.818$ in log-RVOL, i.e. a factor of $e^{0.818}=2.27$ on the RVOL scale — a genuinely wide
interval, which is the honest answer for a 5-day variance forecast.

---

## 2. `SplitConformalPredictor`

```python
cal = SplitConformalPredictor(alpha=0.10)
cal.calibrate(y_cal_log_rvol, yhat_cal_log_rvol)
lo, hi = cal.predict_interval(yhat_test_log_rvol)   # variance scale
```

Implementation details that are correct:

```python
scores = np.abs(y - yhat)
n = len(scores)
level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)   # finite-sample correction
q_ = np.quantile(scores, level)
```

- The $\lceil (n+1)(1-\alpha)\rceil/n$ correction is the right one (Lei et al. 2018) and it is clipped
  at 1.0 so `np.quantile` never sees an out-of-range level.
- `np.isfinite` masking drops NaN calibration pairs without silently shrinking `n` incorrectly.
- Intervals are built on the **log-RVOL scale** and back-transformed:
  $RV_{lo}=e^{2(\hat y-q)}$, $RV_{hi}=e^{2(\hat y+q)}$ → asymmetric on the variance scale, which is
  correct.
- `n_cal_` is stored, so the effective sample size is at least visible.

Note the back-transform omits the Duan smearing factor (the docstring claims it multiplies by it, the
implementation does not). For an *interval* centred on $\hat y$ that is defensible — smearing shifts
the location, and a symmetric log-space band should also shift — but the docstring and the code
disagree. Either apply it to both bounds or fix the docstring.

---

## 3. `RollingConformalPredictor`

```python
rol = RollingConformalPredictor(alpha=0.10, window=252)
lo, hi = rol.predict_rolling(y_cal_log_rvol, yhat_cal_log_rvol,
                             yhat_test_log_rvol, y_test_log_rvol)
```

At each test step $t$: recompute the corrected quantile from the most recent `window` realised absolute
scores, form the interval, then append the realised score at $t$ to the buffer. **The buffer holds only
scores from strictly before $t$** — this is a legitimate online procedure with no leakage.

### 3.1 Why it beats split conformal

Split conformal's single $q$ was estimated on 2020–2021, the highest-volatility two years in the
sample. Applying it to 2022–2026 (a calmer era) gives intervals that are too wide for most days and
therefore over-cover *on average* — yet they under-covered at 90 % (86.2 %), because the score
distribution is not just scaled but reshaped. The rolling window tracks the local score level, so its
coverage lands within ~1 pp at all three levels.

### 3.2 Audit F18 — the guarantee does not apply

The finite-sample coverage theorem requires **exchangeability**. Here:

| Violation | Why |
|---|---|
| Serial dependence | consecutive scores are autocorrelated |
| Heteroskedasticity | the score scale changes by regime |
| Overlapping targets | $RV_{t,t+5}$ and $RV_{t+1,t+6}$ share 4 of 5 returns → scores are ~5-fold dependent |
| Regime shift | 2022–2026 differs from the 2020–2021 calibration era |

So 90.1 % is an **empirical observation**, not a guarantee. Correct wording for the report:

> Rolling conformal intervals achieved 90.1 %, 95.0 % and 99.4 % empirical coverage at 90 %, 95 % and
> 99 % nominal levels over 1 187 out-of-sample days. Because the procedure updates its quantile from
> realised outcomes, it is an online algorithm (Gibbs & Candès 2021) rather than a split-conformal
> guarantee; the finite-sample exchangeability bound does not apply to serially dependent,
> regime-shifting financial data.

### 3.3 The tolerance inconsistency

`run_uncertainty_experiments.py` declares H6 supported if empirical ≥ nominal − 5 pp. At 90 %, split
conformal gives 86.2 % — inside the tolerance, yet `DECISIONS.md` D20 describes that same magnitude as
"systematically degraded". Two documents, two verdicts, one number. Fix the threshold to something
defensible (±2 pp) and re-state H6's verdict honestly: *rolling passes, split fails at 90 %*.

### 3.4 `CoverageMode` is dead code

```python
CoverageMode = Literal["split", "rolling"]
```
declared and never used. Delete it or use it in the driver's type hints.

---

## 4. `coverage_by_regime`

Computes empirical coverage per regime by joining the interval series with `RegimeDetector` labels.
This is the right diagnostic — conditional coverage is what a risk desk needs — and it is what makes
the per-regime columns in §1 possible.

Caveat: the regime labels used here come from the *second* of the three definitions (audit F6), so the
"turbulent" column is not the same population as Phase 6's. See
[10_REGIME_DETECTION.md](10_REGIME_DETECTION.md) §3.

---

## 5. What is missing

| Method | Status | Value |
|---|---|---|
| **ACI** ($\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathbb 1\{\text{miss}\})$) | 📋 absent | the one method with a real drift guarantee |
| **Mondrian / per-regime quantiles** | 📋 absent | coverage *within* each regime |
| **Quantile regression** baseline | 📋 absent | a parametric comparison for width |
| **Interval score / Winkler** | 📋 absent | stops "wide = calibrated" from passing |
| **PIT histogram** | 📋 absent | the single best diagnostic |
| **Change-point-triggered reset** | 📋 absent | ties Phase 6 to Phase 7 |
| ES backtest (Acerbi–Szekely) | 📋 absent | H7 mentions ES; nothing tests it |

---

## 6. Entry point

```
python scripts/run_uncertainty_experiments.py
```

Fits HAR-RV, produces split and rolling intervals at three levels, computes per-regime coverage,
runs the VaR/ES backtest, writes `reports/tables/phase7_conformal_coverage.md` and
`phase7_risk_backtest.md`.

---

## 7. Tests

`tests/test_uncertainty.py` (292 lines) covers: the finite-sample quantile formula, monotone
`q` behaviour as `alpha` grows, interval ordering (`lo <= hi`), positivity on the variance scale,
rolling-window determinism given the same inputs, no-lookahead in the rolling buffer, and the
Kupiec/Christoffersen statistics against hand-computed values. That is unusually thorough for this
project and is why conformal is the module I trust most.

---

## 8. Exercises

1. **Reproduce a `q`.** With 9 calibration scores and $\alpha=0.1$, verify
   $\lceil 10\times0.9\rceil/9=1.0$ and that `q_` equals the maximum score. Explain why the correction
   forces the maximum with only 9 points.
2. **Test the no-lookahead claim.** Feed the rolling predictor a test score series where the first
   value is enormous. Confirm the *first* interval does not widen (the buffer was empty of it).
3. **ACI.** Add the $\alpha$-update with $\gamma\in\{0.005,0.01,0.05\}$, plot $\alpha_t$, and report
   coverage at 90 %. Does it beat 90.1 %?
4. **Mondrian.** Compute per-regime quantiles from validation scores and report per-regime coverage on
   test. Compare band width in the turbulent regime with the global rolling band.
5. **Interval score.** Add Winkler's score. Show numerically that rolling conformal pays for its
   coverage gain in width, and by how much.

---

## 9. Next

[12_FINANCIAL_RISK_PIPELINE.md](12_FINANCIAL_RISK_PIPELINE.md) — VaR, ES and the backtests that
rejected H7.
