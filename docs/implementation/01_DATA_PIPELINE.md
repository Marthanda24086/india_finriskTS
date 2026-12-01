# 01 — DATA PIPELINE

> **Status: ✅ Implemented and verified.** Three instruments, Yahoo Finance via `yfinance`, parquet
> storage with SHA-256 provenance, then a calendar alignment step that produces one 23-column panel.

---

## 1. The chain

```
data/raw/{nifty50,banknifty,indiavix}.parquet + manifest.json
        │  scripts/download_data.py
        ▼
src/indiafints/data/providers.py     YahooProvider / CsvImportProvider / compute_sha256
        ▼
src/indiafints/data/validation.py    DataValidator (8 checks) → reports/tables/data_quality.md
        ▼
src/indiafints/data/alignment.py     align_and_clean → data/interim/aligned_daily.parquet
        ▼
src/indiafints/data/preprocessing.py compute_log_returns, compute_qlike
```

---

## 2. Providers

### 2.1 `YahooProvider` — `src/indiafints/data/providers.py`

| Attribute | Value |
|---|---|
| Tickers | `^NSEI` (NIFTY 50), `^NSEBANK` (NIFTY Bank), `^INDIAVIX` (India VIX) |
| Call | `yf.download(ticker, start=..., end=..., auto_adjust=False, progress=False)` |
| Column handling | flattens the MultiIndex (`('Close','^NSEI')` → `Close`), lowercases to `open/high/low/close/volume` |
| Writes | `data/raw/<name>.parquet` |
| Provenance | `compute_sha256(path)` → `data/raw/manifest.json` |
| `describe()` | returns `{"provider": "yahoo", "is_official": False, ...}` |

**`is_official: False` is the honest flag that matters.** Yahoo's NSE history is an unofficial
mirror. It occasionally disagrees with NSE bhavcopy on holidays and adjusted closes. Rule R2/R9 says
record this, and it is recorded.

Yahoo's `auto_adjust=False` is passed explicitly — without it, `yfinance` silently rewrites OHLC,
which would corrupt the Parkinson/Garman–Klass range features.

### 2.2 `CsvImportProvider`

Loads a manually downloaded NSE file (`Date, Open, High, Low, Close, Volume`) so the pipeline can
run without network access. **It is never called by any script** — it exists as a manual escape
hatch. That is a documentation-vs-code gap worth knowing (audit F12 lists `configs/data.yaml`'s
`provider.fallback: csv` as unread).

### 2.3 The acquisition script — `scripts/download_data.py`

Does four things in sequence: download → validate → align → EDA plots. There is no `--dry-run`, no
`--tickers` filter and no incremental-update path; re-running refetches everything. At ~4 600 rows
per instrument this takes seconds, so the missing incremental mode is a convenience gap, not a
performance problem.

---

## 3. Storage format

| File | Rows | Columns | Size |
|---|---|---|---|
| `data/raw/nifty50.parquet` | 4 619 | date, open, high, low, close, volume | ~100 KB |
| `data/raw/banknifty.parquet` | 4 634 | same | ~100 KB |
| `data/raw/indiavix.parquet` | 4 572 | same | ~90 KB |
| `data/interim/aligned_daily.parquet` | 4 619 | 23 (see below) | ~200 KB |

Parquet because it preserves dtypes (no float→string round-trip), is columnar (fast column subsets),
and is ~10× smaller than CSV here. `pyarrow` is a declared dependency.

### 3.1 Aligned panel columns

`target_open/high/low/close/volume`, `banknifty_open/high/low/close/volume`,
`indiavix_open/high/low/close/volume`, plus `*_is_stale` flags. 23 columns total: the target's 5 +
`*_is_stale` (3) + covariates 5+5+5 = 15 → 23. ✓

---

## 4. Alignment — the subtle part

`src/indiafints/data/alignment.py` — `align_and_clean(target_df, covariate_frames, max_stale_days=3)`:

1. **The target calendar is authoritative.** NIFTY 50's trading days define the index; the
   covariates are reindexed onto it. Correct: you cannot predict volatility on a day the market did
   not trade.
2. **Level columns are forward-filled up to 3 days** and flagged. Needed because India VIX has 4 572
   rows against NIFTY's 4 619 — 47 days where VIX did not print (or printed under a different
   calendar). Filling a *level* for ≤3 days is defensible; flagging it is what makes it honest.
3. **Returns and volume are never filled.** A forward-filled return is a fabricated zero; a
   forward-filled volume is a fabricated number. Both are `NaN`, and the split partitioner drops
   them.
4. **`*_is_stale` flags propagate into nothing.** They are written but no downstream code consumes
   them — a missed opportunity (a `vix_is_stale` feature would tell the model when the implied vol
   input is stale). Priority 3 improvement.

**No holiday calendar is used.** The target's own index *is* the calendar. That is a legitimate
simplification: any holiday list would be a second source of truth, and Yahoo's is not NSE's.

---

## 5. Time zone and the 15:30 IST rule (R4)

All timestamps are **naive dates** at daily frequency. There is no intraday clock anywhere in the
project. The convention is documented in `FeatureMetadata.available_at = "t_close_1530_IST"` and
holds because:

- every feature uses `shift(k≥0)`, `rolling()` or `ewm()` — all backward-looking;
- the target uses `shift(-1)` on a reversed rolling sum, so it starts at $t+1$;
- cross-asset features use **contemporaneous** values of Bank NIFTY and India VIX, which both close
  at 15:30 IST on the same day. Same-session, therefore legal.

**The one place to be careful:** India VIX is computed from option prices and is published slightly
after the equity close. In practice it is available by 15:30–15:35 IST. A strict implementation would
lag VIX by one session. The project does not, and that is a documented, defensible choice (both
close in the same session); it should be stated in any paper. If you want the ultra-conservative
version, add `.shift(1)` in `build_cross_asset_features` and re-run — H1 should weaken slightly.

---

## 6. Error handling as implemented

| Failure | Behaviour |
|---|---|
| Yahoo returns empty frame | raises with the ticker name in the message |
| Column missing after flatten | `KeyError` from the standardiser (fails loudly, good) |
| Non-positive price | caught downstream by `DataValidator` and by the log-return guard |
| Network error | propagates; no retry, no backoff |
| Partial date range | not detected (a short history would silently continue) |

No retries is acceptable for a research pipeline that is run interactively. It is not acceptable for
anything scheduled. Adding `tenacity`-style retry is Priority 2 and ~6 lines.

---

## 7. Caching

There is no cache layer: parquet **is** the cache. `download_data.py` overwrites; every downstream
script reads parquet. That is the simplest design that works at this data size.

---

## 8. How to change the data source

To add, say, NIFTY Midcap 150 (`^NSEMDCP150`) as a second cross-asset input:

1. Add the ticker to `configs/data.yaml` under `tickers`.
2. Extend `download_data.py`'s ticker list (it is a literal there — audit F12 notes the config is
   not read for tickers).
3. Add the frame to the `align_and_clean` call in the same script.
4. Add a `build_cross_asset_features` block reading `<name>_close`. **Note:** the function guards on
   `if "<col>" in aligned_df.columns`, so a missing column silently produces fewer features —
   changing the 65-feature count without an error. Guard the count explicitly in
   `scripts/build_features.py` before proceeding.

Then rerun: download → validate → build_features → all experiments. Expect H1 to move; that is the
point.

---

## 9. Instrument facts you can rely on (verified from the data files)

| Instrument | Rows | First | Last |
|---|---|---|---|
| `^NSEI` | 4 619 | 2008-01-01 | 2026-10-30 |
| `^NSEBANK` | 4 634 | 2008-01-01 | 2026-10-30 |
| `^INDIAVIX` | 4 572 | 2008-01-01 | 2026-10-30 |

The aligned panel is 4 619 × 23. After feature/target NaNs are dropped, the modelling set is
2 869 + 498 + 1 187 = **4 554 rows** — i.e. 65 rows are lost to warm-up (60-day windows) and the
trailing 5-day target horizon.

---

## 10. Exercises

1. **Provenance.** Recompute the SHA-256 of `data/raw/nifty50.parquet` and compare with
   `manifest.json`. Then change one byte and confirm the hash changes.
2. **Staleness.** Count how many `indiavix_*_is_stale` flags are True, and find the longest run. Is
   3 days the right `max_stale_days`?
3. **Same-session VIX.** Lag India VIX by one day and rebuild features. Re-run the H1 ablation. How
   much of the cross-asset gain survives?
4. **Retry.** Wrap `yf.download` in a 3-attempt exponential-backoff loop and simulate a failure by
   pointing at an invalid ticker. Confirm the error message names the ticker.
5. **Guarded feature count.** Add an assertion in `build_features.py` that the produced column count
   is 65 (or whatever the metadata says), then delete the VIX column from the aligned panel and
   confirm the script fails loudly instead of silently dropping 8 features.

---

## 11. Next

[02_DATA_VALIDATION.md](02_DATA_VALIDATION.md) — the eight checks, and why a failing report does not
stop the pipeline.
