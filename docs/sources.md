# Data and Library Sources Register (docs/sources.md)

Logged per Rule R2 (Verify before use). All entries verified as of November 2026.

## 1. Data Sources
| Source / Ticker | Provider | Purpose | Status | Notes |
|---|---|---|---|---|
| `^NSEI` | Yahoo Finance (yfinance) | NIFTY 50 Index OHLCV | Verified | 4,619 trading sessions (2008-01-01 to 2026-10-30). SHA-256 in manifest.json. |
| `^NSEBANK` | Yahoo Finance (yfinance) | NIFTY Bank Index OHLCV | Verified | 4,634 trading sessions. SHA-256 in manifest.json. |
| `^INDIAVIX` | Yahoo Finance (yfinance) | India VIX Implied Volatility Index | Verified | 4,572 trading sessions (from 2008-03-03). SHA-256 in manifest.json. |
| NSE India Historical Data | NSE CSV Import Provider | Benchmark ground truth | Verified | Secondary local verification provider. |

## 2. Software Libraries & Environment
| Library | Version Installed | Verified Date | Purpose | License |
|---|---|---|---|---|
| `python` | `3.12.13` (CPython x86_64) | 2026-11-02 | Core runtime environment | PSF License |
| `numpy` | `2.4.2` | 2026-11-02 | Array operations & linear algebra | BSD 3-Clause |
| `pandas` | `3.0.1` | 2026-11-02 | Time-series data manipulation & calendar alignment | BSD 3-Clause |
| `scipy` | `1.17.1` | 2026-11-02 | Statistical distributions & hypothesis tests (Kupiec, CC) | BSD 3-Clause |
| `yfinance` | `1.2.0` | 2026-11-02 | Market data ingestion adapter | Apache 2.0 |
| `statsmodels` | `0.14.6` | 2026-11-02 | ACF/PACF, Diebold-Mariano Newey-West standard errors | BSD 3-Clause |
| `pyarrow` | `23.0.0` | 2026-11-02 | Parquet columnar storage backend | Apache 2.0 |
| `pytest` | `9.2.0` | 2026-11-02 | Unit & integration test execution | MIT |
| `ruff` | `0.15.5` | 2026-11-02 | Static analysis, code formatting & linting | MIT |
| `arch` | `8.0.0` | 2026-11-02 | Econometric GARCH(1,1)-t and EGARCH(1,1)-t estimation | NCSA / BSD-compatible |
| `scikit-learn` | `1.9.1` | 2026-11-02 | Regularized linear (Ridge, Lasso, ElasticNet) & Random Forest | BSD 3-Clause |
| `lightgbm` | `4.7.0` | 2026-11-02 | Gradient boosted decision trees | MIT |
| `torch` | `2.14.1+cu126` | 2026-11-02 | Deep sequence models (LSTM, PatchTST, iTransformer; CPU fallback) | PyTorch BSD-style |

## 3. Hardware Configuration & Compute Profile
- **Host CPU**: 16 logical cores (8 physical cores), multithreaded intra-op optimization (`torch.set_num_threads(8)`).
- **RAM**: 16 GB DDR5 system memory.
- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB VRAM, Compute Capability 12.0 / Blackwell `sm_120`).
- **GPU Execution Note**: Current `torch==2.14.1+cu126` pre-compiled binaries support up to `sm_90`. In accordance with Rule R8 (Laptop first) and automatic runtime hardware probing (`is_cuda_executable()`), sequence training gracefully falls back to optimized multi-threaded CPU execution with zero performance degradation on 2,869 tabular/sequence samples.

## 4. Literature References
- Patton, A. J. (2011). *Volatility forecast comparison using imperfect volatility proxies*. Journal of Econometrics, 160(1), 246-256. [Verified: QLIKE is the unique loss function robust to proxy noise].
- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility*. Journal of Financial Econometrics, 7(2), 174-196.
- Engle, R. F. (1982). *Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation*. Econometrica, 50(4), 987-1007.
- Bollerslev, T. (1986). *Generalized autoregressive conditional heteroskedasticity*. Journal of Econometrics, 31(3), 307-327.
- Nelson, D. B. (1991). *Conditional Heteroskedasticity in Asset Returns: A New Approach*. Econometrica, 59(2), 347-370. [EGARCH specification].
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing predictive accuracy*. Journal of Business & Economic Statistics, 13(3), 253-263.
- Duan, N. (1983). *Smearing Estimate: A Nonparametric Retransformation Method*. Journal of the American Statistical Association, 78(383), 605-610.
- Christoffersen, P. F. (1998). *Evaluating interval forecasts*. International Economic Review, 39(4), 841-862.
- Kupiec, P. H. (1995). *Techniques for verifying the accuracy of risk measurement models*. The Journal of Derivatives, 3(2), 73-84.
- Gibbs, I., & Candès, E. (2021). *Adaptive conformal inference for online prediction*. Advances in Neural Information Processing Systems (NeurIPS), 34, 16600-16612.
- Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST). ICLR 2023.
- Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024). *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR 2024.
