# 10 — REGIME DETECTION

> **Status: 🟡 Partial.** `RegimeDetector` (`regimes/detector.py`) is a **rule-based ex-ante
> quantile classifier**, not a probabilistic model. `evaluate_regimes` (`regimes/evaluation.py`)
> ranks models within regimes. **No HMM, CUSUM, BOCPD or change-point code exists** (audit F20).

---

## 1. `RegimeDetector` — the whole class

```python
detector = RegimeDetector(q_low=0.333, q_high=0.667, dd_threshold=-0.10)
detector.fit(train_vix)                  # stores two thresholds
labels = detector.classify(vix, drawdown)  # 'calm' | 'normal' | 'turbulent'
```

| Method | What it does |
|---|---|
| `fit(train_vix, train_drawdown=None)` | `vix_low_threshold = quantile(VIX_train, q_low)`, `vix_high_threshold = quantile(VIX_train, q_high)`. The `train_drawdown` argument is **accepted and ignored**. |
| `classify(vix, drawdown=None)` | start all `"normal"`; `calm` where `vix < low`; `turbulent` where `vix >= high` **or** `drawdown < -0.10` |
| `get_params()` | the two thresholds and `dd_threshold` |

**Fitted values on the shipped data:** 15.90 and 21.03 (the 33.3rd and 66.7th percentiles of India
VIX over 2008–2019). Validation split: 115 calm / 172 normal / 211 turbulent.

### 1.1 It is genuinely ex-ante

Thresholds come from training data only; `classify` uses only same-day VIX and a *trailing* 20-day
drawdown. There is no look-ahead. That is the property that matters most and it is right.

### 1.2 `drawdown` is silently optional

If a caller omits `drawdown`, the turbulent set shrinks to "high VIX only" and results are not
comparable to Phase 6's. The signature allows this without warning. Make `drawdown` required, or
assert it is not `None` in the experiment driver.

### 1.3 `fit` ignores `train_drawdown`

The parameter exists so the API *looks* symmetric with `classify`. Either use it (fit the drawdown
threshold from train too) or delete it. Dead parameters are how APIs lie.

---

## 2. `evaluate_regimes` — the H5 machinery

```python
res = evaluate_regimes({"Model_A": preds_a, "Model_B": preds_b}, y_true_var, regimes)
```

Returns:
- `regime_metrics`: `{regime: [ {model, regime, sample_size, qlike, mse_var, ...} ]}` sorted by QLIKE
- `regime_rankings`: `{regime: [model names in rank order]}`
- `rank_correlations["calm_vs_turbulent"]`: `{spearman_rho, p_value}`
- `h5_supported`: `rho < 0.90`

### 2.1 Phase 6 results (validation)

| Regime | N | #1 | #2 | Notable |
|---|---|---|---|---|
| Calm | 115 | Random Forest (−7.3383) | Ridge (−7.3371) | HAR-RV 11th (−7.1788) |
| Normal | 172 | LSTM (−6.5446) | LightGBM (−6.5430) | |
| Turbulent | 211 | LSTM | Random Forest | Ridge falls to #9 (−5.2840) |

$\rho = +0.385$, $p = 0.217$ → `h5_supported = True`.

### 2.2 Audit F8 — the verdict is not a test

Three separate problems:

1. **The threshold is arbitrary.** H5's stated falsification is "a single model dominates all
   regimes". `rho < 0.90` is not that. Fix: require *rank inversions* (e.g. the calm-#1 is not
   top-3 in turbulent) and test them with a permutation null.
2. **The statistic tests the wrong direction.** A *non-significant* $\rho$ means "cannot distinguish
   the rankings", not "the rankings differ". Reading $p=0.217$ as evidence *for* H5 is a logical
   inversion.
3. **Power is tiny.** Twelve models → Spearman on 12 points has a standard error around 0.3. Nothing
   short of a dramatic reordering could be significant.

A defensible design: per-regime Diebold–Mariano tests between the top model in calm and the top model
in turbulent, plus a bootstrap over days within each regime to get a CI on the rank of each model.
That is Priority 3 and is spelled out in
[../research/07_STATISTICAL_INFERENCE.md](../research/07_STATISTICAL_INFERENCE.md).

### 2.3 A subtle bug worth knowing

```python
p_sub = preds[mask.values] if isinstance(preds, np.ndarray) else preds.loc[mask].values
```

Positional boolean indexing is used for arrays and label indexing for Series. If a caller passes a
NumPy array whose length differs from `y_true_var`, this silently misaligns. Require a `pd.Series`
with the same index — or assert the lengths match.

---

## 3. Audit F6 — three incompatible regime definitions

| Location | Definition |
|---|---|
| `regimes/detector.py` | VIX quantiles 0.333/0.667 **+** drawdown < −10 % |
| `run_uncertainty_experiments.py` | `np.nanpercentile(X_train[vix], 33.33/66.67)`, **no** drawdown, first VIX-matching column |
| `predict_live.py` | **hardcoded** `15.90` / `21.03` |

So "turbulent" in the Phase 6 table, in the Phase 7 coverage table, and in a live prediction are three
different populations. This is the most likely thing a reviewer will notice.

**Fix (P1, ~20 lines):**

```python
# once, in build_features.py
det = RegimeDetector().fit(train_vix)
json.dump(det.get_params(), open("data/processed/regime_params.json", "w"))

# everywhere else
params = json.load(open("data/processed/regime_params.json"))
det = RegimeDetector(**{k: v for k, v in params.items()
                        if k in ("q_low", "q_high", "dd_threshold")})
det.vix_low_threshold, det.vix_high_threshold = params["vix_low_threshold"], params["vix_high_threshold"]
```

Better still: give `RegimeDetector` `to_json`/`from_json` methods and delete the constants.

---

## 4. What is absent

| Method | File | Status |
|---|---|---|
| Gaussian HMM (forward–backward, Viterbi, Baum–Welch) | — | 📋 absent |
| Filtered regime probabilities | — | 📋 absent |
| CUSUM / BOCPD | — | 📋 absent |
| Regime as a model feature | — | 📋 absent |
| Regime-conditional conformal (Mondrian) | — | 📋 absent |
| Markov-switching GARCH | — | 📋 absent |

Theory for each is in [../concepts/12](../concepts/12_MARKET_REGIME_DETECTION.md) and
[../concepts/13](../concepts/13_CHANGE_POINT_DETECTION.md).

---

## 5. Tests

`tests/test_regimes.py` — two tests:
1. `test_regime_detector`: thresholds are ordered, and three hand-picked VIX values classify as
   calm/normal/turbulent.
2. `test_evaluate_regimes`: a synthetic case where Model A is better in calm and Model B in turbulent;
   asserts the rankings and `h5_supported is True`.

That second test is well-designed — it pins the *behaviour* of the ranking machinery. It does not, and
cannot, test whether the H5 *statistic* is meaningful.

**Missing:** the drawdown-driven turbulent path; the `vix >= high` boundary (exactly 21.03); the
`count == 0` skip; the absent-drawdown divergence from §1.2.

---

## 6. Entry point

```
python scripts/run_regime_experiments.py
```

Loads saved validation predictions from `runs/`, builds regimes from train-fitted thresholds, calls
`evaluate_regimes`, writes `reports/tables/phase6_regime_results.md` and figures.

---

## 7. Exercises

1. **Boundary behaviour.** Classify VIX = 15.90 exactly. Which regime? Explain from the code
   (`<` versus `>=`).
2. **Drawdown effect.** Count how many validation days change label when `drawdown` is omitted.
   Those are the days where Phase 6 and Phase 7 disagree.
3. **Persist it.** Implement `to_json`/`from_json`, generate `data/processed/regime_params.json`, and
   make `predict_live.py` load it. Confirm labels are unchanged on the validation set.
4. **Regime as a feature.** Add `is_turbulent` to the feature frame, rerun the ML experiments, and DM
   test against the 65-feature model. Is the regime label redundant given VIX level?
5. **Honest H5.** Replace `rho < 0.90` with a permutation test on the rank-inversion count. Report the
   null distribution and the observed statistic.

---

## 8. Next

[11_UNCERTAINTY_AND_CALIBRATION.md](11_UNCERTAINTY_AND_CALIBRATION.md) — conformal intervals as built.
