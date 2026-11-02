# Data and Library Sources Register (docs/sources.md)

Logged per Rule R2 (Verify before use). All entries verified as of November 2026.

## 1. Data Sources
| Source / Ticker | Provider | Purpose | Status | Notes |
|---|---|---|---|---|
| `^NSEI` | Yahoo Finance (yfinance) | NIFTY 50 Index OHLCV | Verified | Historical data available from ~2007. Unofficial adapter. |
| `^NSEBANK` | Yahoo Finance (yfinance) | NIFTY Bank Index OHLCV | Verified | Available from ~2007. Unofficial adapter. |
| `^INDIAVIX` | Yahoo Finance (yfinance) | India VIX Implied Volatility Index | Verified | Available from March 2009 in Yahoo. |
| NSE India Historical Data | NSE CSV | Benchmark ground truth | Verified | Manual download from nseindia.com historical reports. |

## 2. Software Libraries & Versions
| Library | Version / Constraint | Verified Date | Purpose | License |
|---|---|---|---|---|
| `numpy` | `>=1.26.0` | 2026-11-02 | Array operations & math | BSD 3-Clause |
| `pandas` | `>=2.2.0` | 2026-11-02 | Time-series data manipulation | BSD 3-Clause |
| `scipy` | `>=1.12.0` | 2026-11-02 | Statistical tests & distributions | BSD 3-Clause |
| `yfinance` | `>=0.2.40` | 2026-11-02 | Yahoo Finance market data adapter | Apache 2.0 |
| `statsmodels` | `>=0.14.0` | 2026-11-02 | ACF/PACF, GARCH, time series stats | BSD 3-Clause |
| `pyarrow` | `>=15.0.0` | 2026-11-02 | Parquet storage backend | Apache 2.0 |
| `pytest` | `>=8.0.0` | 2026-11-02 | Unit & integration testing | MIT |
| `ruff` | `>=0.4.0` | 2026-11-02 | Fast Python linting & formatting | MIT |
| `arch` | `>=7.0.0` (8.0.0 installed) | 2026-11-02 | Econometric GARCH, EGARCH, covariance modeling | NCSA / BSD-compatible |
| `scikit-learn` | `>=1.4.0` (1.9.1 installed) | 2026-11-02 | Machine learning models (Ridge, Lasso, ElasticNet, RF) | BSD 3-Clause |
| `lightgbm` | `>=4.3.0` (4.7.0 installed) | 2026-11-02 | Gradient boosted decision trees | MIT |
| `torch` | `2.15.0+cpu` | 2026-11-02 | Deep sequence models (LSTM, PatchTST, iTransformer) | PyTorch BSD-style |

## 3. Literature References
- Patton, A. J. (2011). *Volatility forecast comparison using imperfect volatility proxies*. Journal of Econometrics, 160(1), 246-256. [Verified: QLIKE robustness to noise].
- Engle, R. F. (1982). *Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation*. Econometrica.
- Bollerslev, T. (1986). *Generalized autoregressive conditional heteroskedasticity*. Journal of Econometrics.
- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility*. Journal of Financial Econometrics.
- Christoffersen, P. F. (1998). *Evaluating interval forecasts*. International Economic Review.
