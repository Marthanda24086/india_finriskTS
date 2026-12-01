# 04 — TARGET CONSTRUCTION

> **Status: ✅ Implemented; the target function itself is correct, but the split-boundary handling is
> wrong (audit F2).** `src/indiafints/targets/realised_volatility.py`.

---

## 1. The definition

For forecast origin $t$ (close of day $t$, 15:30 IST) and horizon $h=5$:

$$
RV_{t,t+5}=\sum_{i=1}^{5}r_{t+i}^2,\qquad RVOL_{t,t+5}=\sqrt{RV_{t,t+5}}\ .
$$

Note $i$ starts at **1**: the target contains only *future* returns. That single choice is the whole
of R4 as far as the target is concerned, and it is correct here.

---

## 2. The implementation, line by line

```python
def compute_future_sum(series, horizon=5):
    future_sums = series.iloc[::-1].rolling(window=horizon).sum().iloc[::-1].shift(-1)
    return future_sums
```

Trace it with `series = [s0, s1, s2, s3, s4, s5, s6]`, `horizon = 3`:

| Step | Result |
|---|---|
| `iloc[::-1]` | `[s6, s5, s4, s3, s2, s1, s0]` |
| `.rolling(3).sum()` | `[NaN, NaN, s6+s5+s4, s5+s4+s3, s4+s3+s2, s3+s2+s1, s2+s1+s0]` |
| `iloc[::-1]` | `[s2+s1+s0, s3+s2+s1, s4+s3+s2, s5+s4+s3, s6+s5+s4, NaN, NaN]` |
| `.shift(-1)` | `[s3+s2+s1, s4+s3+s2, s5+s4+s3, s6+s5+s4, NaN, NaN, NaN]` |

At index 0 the value is $s_1+s_2+s_3$ — strictly future, excluding $s_0$. **Correct.** The last
`horizon` rows are `NaN`, which is the mathematically right answer (you cannot know the future at the
end of the sample).

`tests/test_no_leakage.py::test_leakage_2` asserts exactly this, including that perturbing $r_t$
leaves $RV_t$ unchanged.

---

## 3. Six target columns

| Column | Formula | Used by |
|---|---|---|
`target_rv_5d` | $\sum_{i=1}^5 r_{t+i}^2$ | HAR (variance mode), QLIKE evaluation |
`target_rvol_5d` | $\sqrt{RV}$ | vol-scale MAE/RMSE |
`target_log_rvol_5d` | $\ln RVOL=\tfrac12\ln RV$ | **all ML and deep models train on this** |
`target_annualized_rvol_5d` | $RVOL\sqrt{252/5}\times100$ | reporting in % |
`target_parkinson_5d` | $\sum \tfrac{\ln(H/L)^2}{4\ln2}$ | robustness cross-check only |
`target_garman_klass_5d` | $\sum\big(0.5\ln\tfrac HL^2-(2\ln2-1)\ln\tfrac CO^2\big)$ | robustness cross-check only |

The range-based proxies are computed but **never used in any evaluation** — a missed opportunity,
since Patton's robustness result is about QLIKE being robust to *proxy* choice, and comparing
HAR-on-RV against HAR-on-Parkinson would be a two-line demonstration.

---

## 4. Why log-RVOL is the modelling scale

$RV$ is positive and heavily right-skewed. $\ln RVOL=\tfrac12\ln RV$ is approximately symmetric and
roughly Gaussian, which is what a squared-error loss assumes. It also stabilises the variance of the
error across regimes — a diff of 0.05 in log-RVOL means the same *proportional* accuracy in calm and
in crisis, whereas the same diff in variance units does not.

The cost is the **back-transform bias**, handled by Duan smearing (next section).

---

## 5. Duan's smearing correction

If $\hat y=\widehat{\ln RVOL}$, then $\exp(2\hat y)$ estimates the *median* of $RV$, not the mean.
Jensen's inequality: $\mathbb E[e^{2y}]=e^{2\mathbb E[y]}\cdot\mathbb E[e^{2\varepsilon}]$, and the
second factor is $>1$ under any non-degenerate residual.

Duan (1983) estimates it non-parametrically from training residuals $e_i$:
$$
\widehat{\mathbb E}[e^{2\varepsilon}]=\frac1{N}\sum_{i=1}^{N}e^{2e_i},\qquad
\widehat{RV}=\exp(2\hat y)\cdot\frac1N\sum_i e^{2e_i}.
$$

Implemented identically in `HarRvModel` (log mode), `LinearVolatilityModel`, `TreeVolatilityModel`
and `DeepVolatilityModel`; `tests/test_ml_models.py` asserts `smearing_factor >= 0.99`, and
`tests/test_deep_models.py` asserts `> 0.0`.

**A subtlety worth knowing:** the factor is computed on *training* residuals and applied unchanged to
validation/test. If the test residual variance differs (it does — 2022–2026 is calmer), the correction
is slightly mis-sized. This is one contributor to the H7 over-coverage. Per-period recalibration
would fix it; it is not implemented.

---

## 6. Off-by-one review

| Question | Answer | Evidence |
|---|---|---|
| Does $RV_t$ include $r_t$? | **No** | reversed-rolling trace in §2 |
| Does $RV_t$ include $r_{t+5}$? | **Yes**, as its last term | trace shows $s_{t+1..t+5}$ |
| Are the last 5 rows NaN? | **Yes** | `.shift(-1)` on a reversed sum |
| Does the first row have a valid target? | **Yes** — nothing before $t$ is needed | confirmed on the parquet |
| Is the origin label consistent with feature time? | **Yes** — features at $t$ predict $t{+}1..t{+}5$ | by construction |
| Do overlapping targets share returns? | **Yes** — 4 of 5 | matters for DM tests and conformal (handled by Newey–West at lag 4) |

No off-by-one error exists in the target function. The defect is *where* it is applied — see §7.

---

## 7. Audit F2 — the boundary leak (the real bug)

`FeatureBuilder.build_raw_features` computes targets on the **entire aligned series**. Only afterwards
does `partition_splits` slice by date. Therefore:

- The last 5 training rows (≈ 2019-12-25 … 2019-12-31) have targets built from **January 2020**
  returns — validation data.
- The last 5 validation rows have targets built from **January 2022** returns — frozen test data.

**Magnitude:** 5 / 2 869 training rows and 5 / 498 validation rows. Statistically negligible.
**Category:** a real crossing of the R5 test lock in the *label*. It must be fixed because the
project's central claim is "leak-free", and a reviewer who finds this will discount everything else.
It is also trivially fixable:

```python
# in partition_splits, after slicing, for every split except the last:
X_train = X_train.iloc[:-horizon]
y_train = y_train.iloc[:-horizon]
```

That drops rows whose labels reach past the boundary. A 5-row **embargo** on the other side
(dropping the first 5 validation rows) is *not* required for labels, because features use only past
data; it is required for overlapping targets, because $RV_{t-1}$ and $RV_t$ share 4 returns.

**Why the existing tests miss it:** `tests/test_no_leakage.py` checks feature causality, target
lookahead within a series, scaler isolation, trailing NaNs, and perturbation invariance. None of the
five asserts that a split's labels stay inside that split. That is a genuinely good test to add:

```python
def test_split_labels_stay_inside_split(splits, horizon=5):
    for name in ("train", "validation"):
        y = splits[name]["y"]
        last_origin = y.index[-1]
        next_start = {"train": "2020-01-01", "validation": "2022-01-01"}[name]
        # last origin + horizon trading days must be < next_start
        assert last_origin + BDays(horizon) < pd.Timestamp(next_start)
```

---

## 8. Annualisation

$$
RVOL^{\text{ann}}=RVOL\cdot\sqrt{\frac{252}{5}}\cdot100\approx RVOL\times7.0993\times100 .
$$

The factor is $\sqrt{252/5}$, not $\sqrt{252}$: the target spans 5 trading days, so it represents
$5/252$ of a year. Using $\sqrt{252}$ here would overstate annualised vol by $\sqrt5\approx2.24$.
The code gets this right in `compute_target_dataset` (`ann_factor = np.sqrt(252.0/horizon)*100.0`)
and in `models/evaluation.py`.

---

## 9. Exercises

1. **Trace the shift.** Rerun §2's trace in Python with `horizon=5` and confirm the last valid index
   and the trailing NaN count. Assert both in a test.
2. **Prove the exclusion.** Set $r_t=0.10$ (a huge move) and confirm $RV_t$ is unchanged while
   $RV_{t-1}$ changes. That is the cleanest possible demonstration.
3. **Smearing sensitivity.** Compute the smearing factor on train, then on validation. How different
   are they, and what does that imply for the H7 over-coverage?
4. **Fix F2.** Apply the embargo in `partition_splits`, add the containment test, rerun
   `run_baselines.py` and `run_ml_experiments.py`. Report the QLIKE change (expect <0.001) and note
   that the fix's value is integrity, not accuracy.
5. **Proxy comparison.** Evaluate HAR-RV's forecasts against Parkinson and Garman–Klass targets as
   well as close-to-close. Are the model rankings preserved? Patton's robustness result predicts they
   should be.

---

## 10. Next

[05_DATA_SPLITTING.md](05_DATA_SPLITTING.md) — the frozen splits, and what walk-forward would add.
