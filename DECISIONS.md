# DECISIONS.md — Methodological & Architectural Decisions

## 2026-11-02: Initial Project Decisions

### D1: Packaging and Environment Management with uv
- **Decision**: Use `uv` for python virtual environment, package resolution, and command running.
- **Rationale**: `uv` provides blazing fast resolution, cross-platform deterministic lockfiles, and direct Python runtime management.
- **Alternatives Rejected**: Standard `pip` + `venv` (slow, lack of lockfile discipline); `conda` (heavyweight, unnecessary overhead).

### D2: Frozen Chronological Train/Val/Test Split
- **Decision**: Train: 2008-01-01 to 2019-12-31; Val: 2020-01-01 to 2021-12-31; Test: 2022-01-01 to end.
- **Rationale**: Enforces Rule R5 (Test lock). Validation captures the acute COVID shock (March 2020) and subsequent bull regime, testing model adaptation without leaking test data (2022+ post-COVID, rate hiking, Ukraine shock).
- **Alternatives Rejected**: K-fold cross validation (violates causality and autocorrelated structure in time-series); random train/val split (severe data leakage).

### D3: Data Immutability and Manifest Provenance
- **Decision**: Raw data stored in `data/raw/` in Parquet/CSV formats with strict SHA-256 hash manifests in `manifest.json`.
- **Rationale**: Guarantees reproducibility (Rule R7). Raw data is never modified in-place; all transformations live in `data/interim/` or pipeline steps.
- **Alternatives Rejected**: Downloading directly into memory during runs (not reproducible if web endpoints change or drift).

### D4: Target Variable Definition (5-day Realised Variance Proxy)
- **Decision**: Primary target is 5-trading-day sum of squared log returns: $RV_{t, t+5} = \sum_{i=1}^5 r_{t+i}^2$, modeled primarily on $\log(RVOL)$ scale.
- **Rationale**: Close-to-close returns are reliably available across 17+ years. While high-frequency intraday data provides cleaner volatility proxies, daily close-to-close is accessible and standard when paired with proxy-robust losses (QLIKE, Patton 2011).
- **Alternatives Rejected**: 1-day variance (too noisy for macro/swing asset management); price return prediction (violates non-price prediction mandate).

### D5: Missing Data & Calendar Alignment Policy
- **Decision**: Returns are never forward-filled. Secondary level features (e.g. India VIX) can be forward-filled up to 3 days with an explicit boolean staleness indicator.
- **Rationale**: Forward-filling prices generates false 0 returns, artificially suppressing volatility estimates. Secondary level variables can tolerate brief holiday mismatches if explicitly flagged.
- **Alternatives Rejected**: Naive `.ffill()` across all columns (generates zero-return spikes); dropping mismatched rows (desynchronizes time steps).
