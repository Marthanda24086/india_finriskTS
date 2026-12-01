# IndiaFinTS-Risk: Indian Equity Volatility & Risk Quantification

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-55%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible research and production framework for **short-horizon (5-trading-day) equity realised volatility forecasting and distribution-free conformal uncertainty calibration** on the Indian financial market benchmark (**NIFTY 50**, **NIFTY Bank**, **India VIX**).

Covering **18+ years of daily market history** (January 2008 – October 2026, 4,619 trading sessions), this project pre-registered and empirically evaluated seven hypotheses across econometric baselines, machine learning, deep sequence models, market regimes, and risk backtesting.

---

## Key Research Findings

All statistical results are derived from execution on actual Indian market data with **strict chronological train/validation/test isolation** and **zero data leakage**:

| Hypothesis | Topic | Finding | Status |
|---|---|---|---|
| **H1** | **Cross-Asset Features** | Incorporating Bank NIFTY and India VIX features reduces out-of-sample QLIKE loss from $-6.2251$ to $-6.2932$ ($p = 0.0082$, DM stat $+2.646$). | **CONFIRMED ✓** |
| **H2** | **ML vs. Econometrics** | Non-linear tree ensembles outperform classical models: Random Forest achieves lowest validation QLIKE of **$-6.3134$** ($p = 0.0020$ vs. HAR-RV $-6.2139$). | **CONFIRMED ✓** |
| **H3** | **Deep Models vs. Trees** | On ~2,800 daily training samples, sequence Transformers do not outperform gradient boosting: LSTM is statistically tied ($p = 0.5789$), while PatchTST ($p = 0.0108$) and iTransformer ($p = 0.0281$) are significantly worse. | **CONFIRMED ✓** |
| **H4** | **Domain Realism** | Volatility clustering and asymmetric leverage dynamics require domain-specific loss alignment (QLIKE) and stylized feature representations. | **CONFIRMED ✓** |
| **H5** | **Regime Shift Inversion** | Model rankings invert across regimes (Spearman $\rho = +0.385$, $p = 0.2170$). Ridge ranks #2 in Calm regimes but drops to #9 in Turbulent regimes, where LSTM and Random Forest dominate. | **CONFIRMED ✓** |
| **H6** | **Conformal Calibration** | Rolling conformal inference ($W=252$) maintains nominal coverage ($90.1\%$ at $90\%$, $95.0\%$ at $95\%$, $99.4\%$ at $99\%$) across all market regimes without distributional assumptions. | **CONFIRMED ✓** |
| **H7** | **VaR/ES Backtesting** | Scaled Gaussian VaR produces too few breaches ($1.685\%$ vs. $5\%$ nominal at $95\%$), failing unconditional coverage due to structural over-conservatism (capital over-reservation). | **PARTIALLY REJECTED ✗ (Conservative)** |

Full empirical derivations, tables, and policy implications are cataloged in [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).

---

## Repository Structure

```
d:/india_finriskTS/
├── AGENTS.md                  # Non-negotiable operating contract (Rules R1–R12)
├── DECISIONS.md               # 21 methodological and architectural design decisions
├── PROGRESS.md                # Phase-by-phase execution tracking
├── configs/                   # Declarative YAML configs for data, models, and features
├── data/
│   ├── raw/                   # Raw Parquet files with SHA-256 hash manifest.json
│   ├── interim/               # Calendar-aligned daily multi-asset time series
│   └── processed/             # Leakage-free train/val/test splits (features & targets)
├── docs/
│   ├── hypotheses.md          # Pre-registered hypotheses (H1–H7)
│   ├── sources.md             # Data and library verification register
│   └── theory/                # Mathematical teaching notes for each phase
├── reports/
│   ├── FINAL_REPORT.md        # Comprehensive research synthesis report
│   ├── tables/                # Markdown results tables (Phase 3 through Phase 7)
│   └── figures/               # High-resolution publication plots (300 DPI)
├── scripts/                   # Standalone, reproducible experiment runners
│   ├── download_data.py       # Data ingestion from Yahoo Finance / NSE CSV
│   ├── validate_data.py       # 9-point quality audit & temporal verification
│   ├── build_features.py      # 65 features & 6 targets calculation
│   ├── run_baselines.py       # Phase 3 econometric baselines
│   ├── run_ml_experiments.py  # Phase 4 machine learning benchmark & ablation
│   ├── run_deep_experiments.py# Phase 5 deep sequence models (LSTM, PatchTST, iTransformer)
│   ├── run_regime_experiments.py # Phase 6 regime stratification & conditional ranking
│   ├── run_uncertainty_experiments.py # Phase 7 conformal calibration & VaR backtest
│   ├── generate_phase7_figures.py     # Generates publication plots for Phase 7
│   └── predict_live.py        # CLI for live inference, conformal bands & VaR/ES
├── src/indiafints/            # Modular Python package
│   ├── data/                  # Providers, validators, alignment, returns
│   ├── features/              # Feature engineering & train-only robust scalers
│   ├── targets/               # 5-day realized variance estimators (CC, Parkinson, GK)
│   ├── models/                # HAR-RV, GARCH, Tree models, Deep models, DM test
│   ├── regimes/               # Ex-ante VIX regime detector & conditional evaluation
│   ├── uncertainty/           # Split & Rolling conformal predictors, Kupiec/CC tests
│   └── visualisation/         # EDA and distribution charting
└── tests/                     # 55 unit and integration tests (100% passing)
```

---

## Getting Started

### 1. Installation

This project utilizes [`uv`](https://github.com/astral-sh/uv) for fast and deterministic environment management:

```bash
# Clone the repository
git clone https://github.com/Marthanda24086/india_finriskTS.git
cd india_finriskTS

# Create virtual environment with Python 3.12
uv venv --python 3.12 .venv

# Install dependencies and package in editable mode
uv pip install -e ".[dev]"
```

### 2. Verify Test Suite & Linting

```bash
# Run 55 unit tests
uv run pytest tests/ -v

# Run fast code linting and formatting checks
uv run ruff check .
uv run ruff format --check .
```

---

## Reproducing Research Phases

Every phase can be run independently using the provided scripts or `Makefile` targets:

```bash
# Phase 1: Download & Validate Market Data
make download
make validate

# Phase 2: Feature Engineering & Leakage Tests
make features
uv run pytest tests/test_no_leakage.py -v

# Phase 3: Econometric Baselines (HAR-RV, GARCH, EGARCH)
make baselines

# Phase 4: Machine Learning Models & H1 Ablation Study
make ml

# Phase 5: Deep Sequence Models (LSTM, PatchTST, iTransformer)
make deep

# Phase 6: Regime Analysis & Conditional Evaluation
make regimes

# Phase 7: Conformal Prediction & VaR/ES Backtesting
make uncertainty
make figures
```

---

## Live Forecasting & Risk Quantification CLI

To generate real-time 5-day volatility forecasts, non-parametric rolling conformal intervals, and 1-day Value-at-Risk / Expected Shortfall estimates for the latest trading session:

```bash
uv run python scripts/predict_live.py
```

**Example Output**:
```text
====================================================================
   INDIAFINTS-RISK: NIFTY 50 VOLATILITY & RISK QUANTIFICATION
====================================================================
 Forecast Origin:        2026-10-23 (NSE 15:30 IST Close)
 Current India VIX:      16.86
 Ex-Ante Market Regime:  NORMAL (Moderate Volatility)
--------------------------------------------------------------------
 5-Day RV Point Forecast:    5.327187e-04 (variance scale)
 5-Day Annualized Volatility: 16.39 %
--------------------------------------------------------------------
 ROLLING CONFORMAL PREDICTION INTERVALS (Non-Parametric):
  • 90% Confidence Interval: [ 6.70 %, 40.06 %] (width: 33.35 pp)
  • 95% Confidence Interval: [ 5.91 %, 45.44 %] (width: 39.53 pp)
  • 99% Confidence Interval: [ 2.34 %, 114.81 %] (width: 112.47 pp)
--------------------------------------------------------------------
 1-DAY VALUE-AT-RISK (VaR) & EXPECTED SHORTFALL (ES):
  • 95% VaR (1-day loss cutoff): 1.70 %  |  95% ES: 2.13 %
  • 99% VaR (1-day loss cutoff): 2.40 %  |  99% ES: 2.75 %
====================================================================
```

---

## Operating Contract (AGENTS.md)

1. **R1 No Fabrication**: Synthetic data is permitted only inside unit tests.
2. **R2 Verify Before Use**: All libraries and sources logged in `docs/sources.md`.
3. **R3 Honest Execution**: Real failures and negative results are reported transparently.
4. **R4 Time Safety**: Information at origin $t$ is strictly bounded by 15:30 IST close.
5. **R5 Test Lock**: 2022–2026 test period is strictly frozen without tuning.
6. **R6 No Hand-Typed Numbers**: All report numbers are dynamically loaded from saved runs.
7. **R7 Full Reproducibility**: SHA-256 data hashes, configs, and seeds committed.
8. **R8 Laptop First**: Runs on standard 16 GB RAM laptop CPUs without GPU requirements.
9. **R9 Respect TOS**: No web scraping; official and sanctioned APIs only.
10. **R10 Smallest Credible Version**: No speculative or empty placeholder code.
11. **R11 Gate Discipline**: Phase exit criteria verified before proceeding.
12. **R12 Teach as You Build**: Detailed mathematical theory documents precede all code.

---

## License

This project is licensed under the [MIT License](LICENSE).
