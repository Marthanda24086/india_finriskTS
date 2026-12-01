# 05 — DATA SPLITTING

> **Status: 🟡 Partial.** Frozen chronological splits and train-only scaling are implemented and
> verified. **Purge/embargo and walk-forward are NOT implemented** (audit F2, F20).

---

## 1. The three splits

`configs/split.yaml`:

| Split | Configured | Realised in the data | Rows | Purpose |
|---|---|---|---|---|
| train | 2008-01-01 → 2019-12-31 | 2008-03-28 → 2019-12-31 | 2 869 | fit everything |
| validation | 2020-01-01 → 2021-12-31 | 2020-01-01 → 2021-12-31 | 498 | model selection, H1/H2/H3/H5 |
| test | 2022-01-01 → 2026-10-23 | 2022-01-03 → 2026-10-23 | 1 187 | **once**, H6/H7 |

Train starts 2008-03-28, not 2008-01-01, because the 60-day volatility window consumes the first ~60
trading days. That is correct behaviour, not a bug.

The test window is 4 years 10 months, longer than originally planned — a consequence of the project
running in late 2026. More test data is good; the *freeze* is what matters.

---

## 2. How the split is applied

`FeatureBuilder.partition_splits(features_df, targets_df, split_config)`:

```python
combined = pd.concat([features_df, targets_df], axis=1).dropna()
X_all, y_all = combined[features_df.columns], combined[targets_df.columns]

X_train = X_all.loc[(X_all.index >= train_start) & (X_all.index <= train_end)]
...
scaler = RobustTrainScaler(); scaler.fit(X_train)     # train only — correct
X_train_scaled = scaler.transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)
```

Three correct decisions:
1. `dropna()` on the **joined** frame, so a row is kept only if both features and target exist.
2. Date-range slicing, not positional slicing (robust to a missing day).
3. Scaler fitted on train only, with a leakage test proving it.

One incorrect decision: no embargo (§4).

Output dict: `{"train": {"X_raw","X_scaled","y"}, "validation": {...}, "test": {...}}`, persisted as
six parquet files (`{split}_features_raw.parquet`, `{split}_features_scaled.parquet`,
`{split}_targets.parquet`).

---

## 3. Why chronological, and why frozen

**Chronological** because financial data is not exchangeable. A random 80/20 split would train on
2024 and test on 2010 — the model would "know" the GFC was coming.

**Frozen** because of R5: if you look at test performance and then change the model, test has become
validation and you no longer have an out-of-sample estimate. The project does honour this in the
scripts: all model selection is on validation, and test is read only by
`run_uncertainty_experiments.py` and `predict_live.py`.

**One honest caveat** (already in the audit): H6 and H7 were evaluated on test *after* Phase 5's
results were known, and the pass tolerances in `run_uncertainty_experiments.py` were chosen with that
knowledge. That is a mild garden-of-forking-paths risk, worth a sentence in any paper.

---

## 4. Purge and embargo — the missing piece

With a 5-day overlapping target, three distinct separations are needed:

```
... train row t-1  |  train row t  ||  validation row v ...
     labels end t+4   labels end t+5      labels end v+4
```

1. **Purge (before the boundary).** Drop the last $h-1$ training rows whose *labels* overlap the
   validation period. Here, drop the last 5. **Missing.**
2. **Embargo (after the boundary).** Drop the first $h-1$ validation rows, because their labels
   overlap *each other* with the training-derived model state and because consecutive labels are
   dependent. Standard in López de Prado's framework. **Missing.**
3. **Scaler isolation.** ✅ Present.

Neither omission changes a headline number materially (5 rows out of 2 869). Both are standard
practice and both are cheap. The correct implementation:

```python
H = split_config["target"]["horizon_days"]     # 5

def purge_embargo(frame, is_last: bool):
    out = frame.iloc[: -H] if not is_last else frame   # purge
    return out

X_train, y_train = purge_embargo(X_train, False), purge_embargo(y_train, False)
X_val,   y_val   = purge_embargo(X_val,   False), purge_embargo(y_val,   False)
# optionally also drop the first H-1 validation rows (embargo)
```

---

## 5. Walk-forward validation — not implemented

The project uses a **single fixed split**. Walk-forward (rolling or expanding re-estimation) would
answer a different and more realistic question: "if I retrained every month, what would my forecast
quality be?"

Comparison:

| Scheme | Re-estimates | Answers | Cost |
|---|---|---|---|
| Fixed split (current) | once | "is the model better, given one training sample?" | 1 fit |
| Expanding window | every step | "does more history help?" | ~$T$ fits |
| Rolling window | every step, fixed length | "does recent history alone suffice?" | ~$T$ fits |

At 0.004 s per HAR fit and 0.064 s per LightGBM fit, expanding-window retraining over 498 validation
origins is **~2 s for HAR and ~32 s for LightGBM**. Utterly affordable — the absence of walk-forward
is a scope choice, not a compute constraint.

For deep models (11–196 s per fit) walk-forward is infeasible without checkpointing; that asymmetry is
worth stating in the paper, and it is itself a finding: *cheap models can be honestly walk-forward
evaluated; expensive ones usually are not.*

---

## 6. Hyper-parameter selection protocol (what to do when you tune)

Correct procedure, if you add tuning (Priority 2):

1. Inner time-series CV **on train only**, expanding folds, each with a 5-row purge and 5-row
   embargo.
2. Pick the configuration with the best mean inner-validation QLIKE.
3. Refit on all of train.
4. Report on the frozen test **once**.

`sklearn.model_selection.TimeSeriesSplit` does not purge; you must slice manually:

```python
def purged_folds(n, k=5, horizon=5):
    bounds = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        tr_end = bounds[i + 1] - horizon          # purge
        yield np.arange(0, tr_end), np.arange(bounds[i + 1], bounds[i + 2])
```

---

## 7. Leakage tests that exist

`tests/test_no_leakage.py`, five tests:

| Test | Asserts |
|---|---|
| `test_leakage_1` | perturbing a future return does not change any feature at $t$ |
| `test_leakage_2` | $RV_t=\sum r^2_{t+1..t+5}$, and perturbing $r_t$ leaves it unchanged |
| `test_leakage_3` | scaler parameters unaffected by extreme test values |
| `test_leakage_4` | trailing NaN count equals the horizon |
| `test_leakage_5` | shuffled future invariance (features are causal under permutation of the future) |

**Missing:** split-label containment (F2), regime-threshold isolation for `predict_live.py`'s
hardcoded constants (F6), and conformal calibration-window isolation.

---

## 8. Exercises

1. **Verify the counts.** Load the three parquet pairs and print shapes and index bounds. Reconcile
   4 619 − 65 = 4 554.
2. **Break the scaler.** Fit it on train, then transform a test set containing a value 1e6. Confirm
   the transformed train values are unchanged. Explain why.
3. **Implement the purge.** Add the §4 code, add the containment test from
   [04](04_TARGET_CONSTRUCTION.md) §7, and confirm all tests pass.
4. **Walk-forward HAR.** Retrain HAR-RV at every validation origin using an expanding window;
   compare QLIKE against the single-fit result. Does re-estimation help?
5. **Purged CV.** Implement `purged_folds`, tune LightGBM's `num_leaves` ∈ {7,15,31} on train, and
   report both the chosen value and the resulting validation QLIKE. Compare with the current 15.

---

## 9. Next

[06_BASELINE_MODELS.md](06_BASELINE_MODELS.md) — HAR-RV, GARCH, EGARCH, GJR.
