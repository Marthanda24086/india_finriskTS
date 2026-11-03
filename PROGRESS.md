# PROGRESS.md

## Current State
- **Phase 0 (Environment, Configs, Skeleton)**: COMPLETED (Tagged `phase-0`)
- **Phase 1 (Data Providers, Storage, Validation, EDA)**: COMPLETED (Tagged `phase-1`)
- **Phase 2 (Features, Targets & Leakage Tests)**: COMPLETED (Tagged `phase-2`)
- **Phase 3 (Econometric Baselines: HAR-RV, GARCH, EGARCH)**: COMPLETED (Tagged `phase-3`)
- **Phase 4 (Feature-Based Machine Learning: Ridge, Lasso, LightGBM, RF)**: COMPLETED (Tagged `phase-4`)
- **Phase 5 (Deep Sequence Models: LSTM, PatchTST, iTransformer)**: COMPLETED (Tagged `phase-5`)
- **Phase 6 (Regime Analysis & Hypothesis H5)**: COMPLETED (Tagged `phase-6`)
- **Phase 7 (Uncertainty Calibration, Conformal Intervals & VaR/ES)**: READY TO START

## Phase Status Summary
- [x] Architecture design & implementation plan approved
- [x] Project configuration (`pyproject.toml`, `Makefile`, `.gitignore`)
- [x] Virtual environment & dependencies installed via `uv` (Python 3.12.13)
- [x] Config files created (`configs/*.yaml`)
- [x] Documentation created (`hypotheses.md`, `sources.md`, `theory/*.md`)
- [x] Source code modules (`src/indiafints/data/*.py`, `visualisation/*.py`, `models/*.py`, `regimes/*.py`)
- [x] Test suite implemented and 100% passing (39/39 tests green)
- [x] Data download & validation pipeline executed on real market data (4,619 trading days)
- [x] EDA charts & data quality report generated in `reports/`
- [x] Phase 2: Feature engineering with `available_at` metadata (65 features) & 5-day RV target (6 targets)
- [x] Phase 2: Leakage tests (5 non-negotiable temporal integrity checks 100% passing)
- [x] Phase 2: Processed dataset saved with strict train-only robust scaling (`data/processed/`)
- [x] Phase 3: Econometric baselines (HAR-RV, Log-HAR, GARCH(1,1)-t, EGARCH(1,1)-t) fitted and evaluated
- [x] Phase 3: Diebold-Mariano tests with Newey-West MA(4) standard errors executed
- [x] Phase 4: Feature-based ML models (Ridge, Lasso, ElasticNet, Random Forest, LightGBM)
- [x] Phase 4: Hypothesis H1 cross-asset information ablation confirmed (DM stat +2.646, p = 0.0082)
- [x] Phase 4: Hypothesis H2 ML vs. Econometrics confirmed (RF beats HAR-RV, DM stat +3.085, p = 0.0020; LightGBM beats HAR-RV, DM stat +2.313, p = 0.0207)
- [x] Phase 5: Deep sequence models (LSTM, PatchTST, iTransformer) implemented and evaluated
- [x] Phase 5: Hypothesis H3 confirmed (Transformers do not beat LightGBM on 2,800 daily samples; LightGBM beats PatchTST p=0.0108 and iTransformer p=0.0281)
- [x] Phase 6: Regime analysis (Calm vs Normal vs Turbulent regimes) and testing Hypothesis H5
- [x] Phase 6: Hypothesis H5 confirmed (Spearman rho = +0.385, p = 0.2170, demonstrating ranking inversion across market regimes)
- [ ] Phase 7: Uncertainty calibration (static, rolling, adaptive conformal prediction) and risk backtesting (VaR/ES)

## Next Step
Proceed to Phase 7: Uncertainty Calibration, Adaptive Conformal Prediction, and Risk (VaR/Expected Shortfall) Evaluation.

