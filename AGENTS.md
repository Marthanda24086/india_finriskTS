# AGENTS.md — IndiaFinTS-Risk Operating Contract & State

## 1. Operating Contract (Non-Negotiable)
- **R1 No fabrication**: No invented APIs, papers, citations, licenses, results, or data. Synthetic data only inside unit tests. Unverified items marked UNVERIFIED.
- **R2 Verify before use**: Check docs/repos before depending on any library, ticker, dataset, or model. Log in `docs/sources.md` with date.
- **R3 Honest execution**: Never report a model or experiment as run unless executed. Report failures with real cause.
- **R4 Time safety**: Feature at origin $t$ may use only information available by close of $t$ (NSE 15:30 IST). Overseas series lagged to next session.
- **R5 Test lock**: Final test period is strictly frozen. No tuning, feature selection, or design on test data.
- **R6 No hand-typed numbers**: All report tables/figures generated from saved experiment outputs.
- **R7 Reproducibility**: Record config, seed, git commit, data hash, library versions, timings.
- **R8 Laptop first**: CPU-only runnable on standard laptop. Check disk/RAM before any download > 500 MB.
- **R9 Terms and licenses**: Respect source TOS. No scraping. Document non-commercial licenses.
- **R10 Smallest credible version first**: No empty modules or speculative abstractions.
- **R11 Gate discipline**: Do not start a phase until previous phase exit gate passes.
- **R12 Teach as you build**: Mathematical notes and explanations precede each implementation.

## 2. Evaluation Design & Data Split
- Origin $t$: 15:30 IST on trading day $t$.
- Target: 5-day cumulative realised variance $RV_{t, t+5} = \sum_{i=1}^5 r_{t+i}^2$ and $RVOL = \sqrt{RV}$.
- Train: 2008-01-01 to 2019-12-31 (~12 years, covers GFC 2008).
- Validation: 2020-01-01 to 2021-12-31 (2 years, COVID shock & recovery).
- Test (FROZEN): 2022-01-01 to latest available (~3+ years).

## 3. Project Status
- **Current Status**: All Phases Complete (Phase 0 through Phase 8).
- **Completed Phases**:
  - Phase 0 (Repo Setup, Environment & Configs)
  - Phase 1 (Data Ingestion, Verification, Quality Audit & EDA)
  - Phase 2 (Features, Targets & Non-Negotiable Leakage Tests)
  - Phase 3 (Econometric Baselines: HAR-RV, GARCH, EGARCH)
  - Phase 4 (Feature-Based Machine Learning Models: Ridge, Lasso, ElasticNet, RF, LightGBM)
  - Phase 5 (Deep Sequence Models: LSTM, PatchTST, iTransformer)
  - Phase 6 (Regime Analysis & Conditional Model Evaluation)
  - Phase 7 (Uncertainty Calibration, Conformal Prediction & Risk Backtesting)
  - Phase 8 (Final Research Synthesis & System Audit)
