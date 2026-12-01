# 02 — DATA VALIDATION

> **Status: ✅ Implemented.** `src/indiafints/data/validation.py` — `DataValidator` with **eight**
> checks (the docstring and report claim nine; see §5). It is assertion-based: it reports, it does
> not repair, and a FAILED report does not halt the pipeline.

---

## 1. What it produces

```python
from indiafints.data.validation import DataValidator
report = DataValidator().validate(df, ticker="^NSEI")
report.is_valid          # True iff no ERROR-severity finding
report.to_markdown()     # table for reports/tables/data_quality.md
```

Dataclasses: `ValidationFinding(check_name, severity, message, details)` and
`ValidationReport(ticker, total_rows, start_date, end_date, findings)`.

Severities: `ERROR` (data unusable), `WARNING` (suspicious, proceed), `INFO` (expected).

---

## 2. The eight checks

| # | `check_name` | Severity | Rule | Why it matters for this project |
|---|---|---|---|---|
| 1 | `duplicate_dates` | ERROR | `df.index.duplicated().sum() == 0` | a duplicated date double-counts a return and silently shifts every lag |
| 2 | `monotonic_index` | ERROR | index strictly increasing | `rolling`, `shift` and `reindex` all assume it |
| 3 | `non_positive_price` | ERROR | `Open/High/Low/Close > 0` | `log(P_t/P_{t-1})` is undefined; `compute_log_returns` also raises |
| 4 | `ohlc_consistency` | ERROR | `Low ≤ Open,Close,High` and `High ≥ Open,Close` (1e-6 tolerance) | Parkinson and Garman–Klass would produce $\log(H/L)<0$ → negative variance |
| 5 | `stale_price_runs` | WARNING | ≥3 consecutive identical closes | a stale print gives a fabricated zero return, which enters $r^2$ |
| 6 | `zero_or_missing_volume` | INFO/WARNING | zero or NaN volume | indices legitimately report 0 volume; not an error |
| 7 | `calendar_gaps` | WARNING | any gap > 5 calendar days | Diwali/Christmas clusters, plus genuine missing data |
| 8 | `extreme_returns` | WARNING | $\lvert r\rvert>15\%$ | catches unadjusted splits — a −90 % "return" would destroy the variance target |

### 2.1 Check 5 in detail (the one that is subtly wrong)

```python
consecutive_diff = (df["Close"] != df["Close"].shift(1)).astype(int).cumsum()
run_lengths = df.groupby(consecutive_diff)["Close"].transform("count")
stale_mask = (run_lengths >= max_stale_days) & (df["Close"] == df["Close"].shift(1))
```

`cumsum` of "changed" builds a run id, and `transform("count")` gives the length of each run. The
mask then requires *both* a long run **and** that the row equals the previous close — so the first
row of a run is excluded (correct) but a run of exactly `max_stale_days` identical closes reports
`max_stale_days − 1` stale rows. Minor, off-by-one-ish, and it never produced a false PASS. Document
it; do not "fix" it without a test.

### 2.2 Check 8 threshold

15 % daily is a *split/error* detector, not a tail detector. Indian indices do not move 15 % in a
day; individual stocks do. March 2020's worst NIFTY day was about −13 %. So 15 % is deliberately
above any genuine move — a hit means the data is wrong, not that the market was volatile.

---

## 3. What the real data actually reports

`reports/tables/data_quality.md` records the run on the current dataset. Expect: PASSED for all three
instruments, with WARNING-level `calendar_gaps` (festival clusters) and INFO `zero_or_missing_volume`
(indices). No ERROR findings.

---

## 4. The structural weakness: it does not gate the pipeline

`scripts/download_data.py` runs validation and then continues regardless of `report.is_valid`. There
is no `sys.exit(1)`, no exception, no `--strict` flag. So a duplicate-date ERROR would be printed to
a markdown file that nobody reads in the same session, and the corrupted data would flow into every
downstream artefact.

**Recommended (Priority 1, ~5 lines):**

```python
report = validator.validate(df, ticker)
if not report.is_valid:
    raise SystemExit(f"Validation FAILED for {ticker}: see reports/tables/data_quality.md")
```

The reason it matters more than it looks: every reported number in `reports/` inherits the data
quality. Without a gate, "the pipeline ran" is not evidence that "the pipeline ran on valid data".

---

## 5. The nine-versus-eight discrepancy

`DataValidator`'s docstring says "9-point checklist" and the README repeats it; there are eight
`check_name` values in the code. Count them: duplicate_dates, monotonic_index, non_positive_price,
ohlc_consistency, stale_price_runs, zero_or_missing_volume, calendar_gaps, extreme_returns = 8.

This is audit F11-adjacent documentation drift. Either add the ninth check or change the number. The
best candidate for a genuine ninth check — and a useful one:

```python
# 9. Close outside [Low, High]  (OHLC check 4 does not cover this)
outside = ((df["Close"] > df["High"] + 1e-6) | (df["Close"] < df["Low"] - 1e-6)).sum()
```

---

## 6. Missing checks worth adding

| Check | Severity | Rationale |
|---|---|---|
| `close_outside_range` | ERROR | check 4 omits Close vs High/Low bounds |
| `negative_volume` | ERROR | impossible, silently accepted today |
| `date_future` | ERROR | a row dated after today would break the frozen test period |
| `split_jump_continuity` | WARNING | $\lvert r\rvert>50\%$ followed by a flat month = unadjusted split |
| `vix_plausibility` | WARNING | India VIX outside 5–90 is almost certainly wrong |
| `coverage_gap_vs_index` | WARNING | covariate missing >10 % of target trading days |

None of these changes an existing result; they harden the intake.

---

## 7. Tests that exist

`tests/test_validation.py` (111 lines) covers: clean frame passes; duplicate dates ERROR; non-positive
price ERROR; OHLC violation ERROR; extreme return WARNING; empty dataframe ERROR; markdown rendering.
That is good coverage of the implemented checks.

**Not covered:** the staleness off-by-one (§2.1), `calendar_gaps` boundary (exactly 5 vs 6 days), and
the `zero_volume_allowed` toggle path. Three small tests would close it.

---

## 8. Exercises

1. **Break it deliberately.** Duplicate one date, set one Close to 0, and swap a High/Low. Confirm
   you get three ERRORs and `is_valid is False`. Then confirm `download_data.py` still continues —
   and add the gate from §4.
2. **Staleness boundary.** Construct a series with exactly 3 identical closes and check whether the
   report says 2 or 3 stale rows. Explain the count from the code.
3. **Split detector.** Take a series, multiply everything after day 100 by 0.5, and confirm check 8
   fires. Then implement check "split_jump_continuity" and confirm it identifies day 100.
4. **Diwali.** List the 5 largest calendar gaps in `^NSEI` and check them against the NSE holiday
   calendar. Are they all festivals, or is data missing?
5. **Add the ninth check.** Implement `close_outside_range`, add a test, and update the docstring and
   README to say nine.

---

## 9. Next

[03_FEATURE_ENGINEERING.md](03_FEATURE_ENGINEERING.md) — all 65 features, with formulas and leakage
checks.
