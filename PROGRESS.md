# PROGRESS.md

## Current State
- **Phase 0 (Environment, Configs, Skeleton)**: COMPLETED (Tagged `phase-0`)
- **Phase 1 (Data Providers, Storage, Validation, EDA)**: COMPLETED (Tagged `phase-1`)
- **Phase 2 (Features, Targets & Leakage Tests)**: COMPLETED (Tagged `phase-2`)
- **Phase 3 (Econometric Baselines: HAR-RV, GARCH, EGARCH)**: COMPLETED (Tagged `phase-3`)
- **Phase 4 (Feature-Based Machine Learning: Ridge, Lasso, LightGBM)**: READY TO START

## Phase Status Summary
- [x] Architecture design & implementation plan approved
- [x] Project configuration (`pyproject.toml`, `Makefile`, `.gitignore`)
- [x] Virtual environment & dependencies installed via `uv` (Python 3.12.13)
- [x] Config files created (`configs/*.yaml`)
- [x] Documentation created (`hypotheses.md`, `sources.md`, `theory/*.md`)
- [x] Source code modules (`src/indiafints/data/*.py`, `visualisation/*.py`, `models/*.py`)
- [x] Test suite implemented and 100% passing (28/28 tests green)
- [x] Data download & validation pipeline executed on real market data (4,619 trading days)
- [x] EDA charts & data quality report generated in `reports/`
- [x] Phase 2: Feature engineering with `available_at` metadata (65 features) & 5-day RV target (6 targets)
- [x] Phase 2: Leakage tests (5 non-negotiable temporal integrity checks 100% passing)
- [x] Phase 2: Processed dataset saved with strict train-only robust scaling (`data/processed/`)
- [x] Phase 3: Econometric baselines (HAR-RV, Log-HAR, GARCH(1,1)-t, EGARCH(1,1)-t) fitted and evaluated
- [x] Phase 3: Diebold-Mariano tests with Newey-West MA(4) standard errors executed
- [ ] Phase 4: Feature-based ML models (Ridge, Lasso, ElasticNet, LightGBM, Random Forest)

## Next Step
Proceed to Phase 4: Feature-Based Machine Learning Models (Regularized Linear Models & Tree Ensembles).

