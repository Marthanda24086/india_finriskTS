# 07 — PRACTICAL EXERCISES

Three levels. Level 1 verifies you can run and read the project. Level 2 verifies you understand
it. Level 3 is original work that could become a contribution.

Every exercise states its **completion test** — something you can run or show, not "understand".

---

## Level 1 — operate it (a weekend)

### 1.1 Reproduce the headline table
```bash
make features && make baselines && make ml
```
Then open `reports/tables/phase4_ml_results.md` and explain why Random Forest's QLIKE is better
than HAR-RV's while Ridge's is worse.

**Completion test.** You can state the QLIKE gap (HAR −6.2139 vs RF −6.3134) and say what a
"lower is better" negative number means here (it includes the constant −1).

### 1.2 Break it deliberately
Change `configs/features.yaml` `cross_asset.enabled: false`, rebuild features, and re-run Phase 4.

**Completion test.** You observe the column count change from 65 to ~52, nothing warns you, and
you can name the code path that silently skipped the block. (This is a real defect, not a
feature.)

### 1.3 Verify the leakage gate
```bash
uv run pytest tests/test_no_leakage.py -v
```
Then write a *sixth* leakage test: perturb the last 60 days of prices and assert that the feature
matrix up to day $t-60$ is unchanged.

**Completion test.** Your test passes on the current code and fails if you change one `shift(k)`
to `shift(-k)`.

### 1.4 Read the audit
Read [../00_PROJECT_AUDIT.md](../00_PROJECT_AUDIT.md) findings F1–F20.

**Completion test.** Pick three findings and, for each, write the one-line command that
demonstrates it on your machine.

---

## Level 2 — understand it (two to three weeks)

### 2.1 HAR by hand
Fit HAR-RV with `numpy.linalg.lstsq` on the train split and compare to `HarRvModel`.

**Completion test.** Coefficients agree to 1e-8; you can explain why the intercept is large
(the target is a 5-day **sum**, the predictors are daily **means** — audit F15).

### 2.2 GARCH multi-step recursion
Derive $E_t[\sigma^2_{t+k}] = \omega\sum_{j=0}^{k-1}(\alpha+\beta)^j + (\alpha+\beta)^k\sigma^2_t$
and implement it.

**Completion test.** Your 5-day sum matches `GarchBaselineModel` to 1e-8 on the validation index.

### 2.3 QLIKE from first principles
Prove the minimiser is $h=y$; then show numerically that QLIKE prefers a slightly *under*-confident
forecast relative to squared error.

**Completion test.** A plot of mean QLIKE vs $h/y$ with the minimum at 1, plus one sentence on why
QLIKE is asymmetric (it penalises under-prediction of variance more than over-prediction).

### 2.4 Reproduce the regime table
Recompute the calm/normal/turbulent split from `regimes/detector.py` and verify the counts
115 / 172 / 211.

**Completion test.** Your counts match, *and* you can point to the three different regime
definitions in the repo (F6).

### 2.5 Split conformal in ten lines
Implement `SplitConformalPredictor` from scratch (quantile of calibration residuals at
$\lceil(n+1)(1-\alpha)\rceil/n$).

**Completion test.** Coverage on a synthetic iid set is within 2 pp of nominal for
$\alpha \in \{0.1,0.05,0.01\}$.

### 2.6 Count parameters
For `PatchTSTVolatilityNet` and `iTransformerVolatilityNet`, tabulate parameters per layer.

**Completion test.** You compute parameters per training row; anything > 10 at 2 869 rows is the
explanation for H3.

---

## Level 3 — extend it (a month or more)

### 3.1 Fix the boundary leak (audit F2)
Implement the 5-row embargo in `partition_splits` and a test that fails without it.

**Completion test.** Row counts become 2 864 / 493; the new test fails on the old code and passes
on the new. Report how much the headline QLIKE moved — the number itself is the result.

### 3.2 Bootstrap intervals for QLIKE differences (F9)
Implement a stationary block bootstrap (block length 10–20 trading days) over the validation
loss differential.

**Completion test.** A 95 % CI for RF − HAR that either contains 0 or does not; then compare that
conclusion with the DM p-value of 0.0020. If they disagree, say why.

### 3.3 Replace the H5 test (F8)
Test rank inversion with a permutation null instead of `rho < 0.90`.

**Completion test.** A p-value from a stated null, and a verdict that could have come out the
other way.

### 3.4 Student-t VaR (F17)
Replace Gaussian VaR with a fitted Student-t on standardised residuals; rerun Kupiec and
Christoffersen.

**Completion test.** Violation rates move toward nominal at both 95 % and 99 %, and you report the
fitted ν.

### 3.5 Three-state HMM (U20)
Implement a forward pass in log space and run it on $\log r_t^2$.

**Completion test.** Filtered (not smoothed) state probabilities through March 2020 show a clear
turbulent regime, and you can explain why using smoothed states in a backtest is leakage.

### 3.6 Foundation model, zero-shot (U24)
Run Chronos-2 or TimesFM on the same origins, after verifying the licence.

**Completion test.** A QLIKE number on the validation window, produced by code you can rerun, with
the model version pinned. This is the only way H4 stops being "not tested".

---

## Grading yourself honestly

| Signal | Meaning |
|---|---|
| You can state a result and its interval | you are doing research |
| You can state a result and its failure mode | you are doing engineering |
| You can state a result only as a number | you are quoting |
| You changed something and cannot say whether the number moved | you are guessing |

## Suggested order

```
1.1 → 1.3 → 1.4        (operate + read)
2.1 → 2.2 → 2.3        (econometrics core)
2.5 → 2.6              (uncertainty + model size)
3.1 → 3.2              (first original contribution)
3.3 → 3.4 → 3.5 → 3.6  (research programme)
```

## Next

[08_SELF_ASSESSMENT.md](08_SELF_ASSESSMENT.md) — questions with answers, to find your gaps.
