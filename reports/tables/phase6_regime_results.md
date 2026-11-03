# Phase 6: Market Regime Analysis & Conditional Evaluation

Testing Pre-Registered Hypothesis H5: *Relative model rankings change across ex-ante market regimes.*

**Ex-Ante Thresholds (fit on 2008–2019 train)**:
- Calm: VIX < 15.90 (115 sessions)
- Normal: 15.90 <= VIX < 21.03 (172 sessions)
- Turbulent: VIX >= 21.03 or Drawdown < -10% (211 sessions)

### Calm Regime (N = 115)
| Rank | Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) |
|---|---|---|---|---|
| #1 | **Random Forest** | -7.3383 | 0.06 | 3.37% |
| #2 | **Ridge** | -7.3371 | 0.06 | 3.58% |
| #3 | **ElasticNet** | -7.3199 | 0.06 | 3.72% |
| #4 | **LightGBM** | -7.3194 | 0.06 | 3.25% |
| #5 | **Lasso** | -7.3115 | 0.06 | 3.80% |
| #6 | **PatchTST** | -7.3044 | 0.07 | 3.93% |
| #7 | **LSTM** | -7.2921 | 0.07 | 3.94% |
| #8 | **EGARCH(1,1)-t** | -7.2850 | 0.07 | 4.12% |
| #9 | **GARCH(1,1)-t** | -7.2843 | 0.07 | 4.16% |
| #10 | **iTransformer** | -7.2716 | 0.08 | 4.22% |
| #11 | **HAR-RV (Variance)** | -7.1788 | 0.10 | 5.44% |
| #12 | **Log-HAR (Smearing)** | -7.0654 | 0.08 | 4.47% |

### Normal Regime (N = 172)
| Rank | Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) |
|---|---|---|---|---|
| #1 | **LSTM** | -6.5446 | 0.16 | 4.39% |
| #2 | **LightGBM** | -6.5430 | 0.17 | 4.37% |
| #3 | **Random Forest** | -6.5362 | 0.18 | 4.46% |
| #4 | **Ridge** | -6.5292 | 0.17 | 4.46% |
| #5 | **ElasticNet** | -6.5248 | 0.18 | 4.45% |
| #6 | **Lasso** | -6.5236 | 0.18 | 4.47% |
| #7 | **PatchTST** | -6.5018 | 0.20 | 4.94% |
| #8 | **HAR-RV (Variance)** | -6.4993 | 0.21 | 5.55% |
| #9 | **Log-HAR (Smearing)** | -6.4762 | 0.21 | 5.39% |
| #10 | **EGARCH(1,1)-t** | -6.4704 | 0.21 | 5.34% |
| #11 | **iTransformer** | -6.4692 | 0.24 | 5.44% |
| #12 | **GARCH(1,1)-t** | -6.4656 | 0.21 | 5.22% |

### Turbulent Regime (N = 211)
| Rank | Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) |
|---|---|---|---|---|
| #1 | **LSTM** | -5.5875 | 18.20 | 9.24% |
| #2 | **Random Forest** | -5.5733 | 11.22 | 8.63% |
| #3 | **LightGBM** | -5.5303 | 16.22 | 8.71% |
| #4 | **Lasso** | -5.5295 | 31.47 | 9.47% |
| #5 | **ElasticNet** | -5.4951 | 23.44 | 8.94% |
| #6 | **HAR-RV (Variance)** | -5.4553 | 18.98 | 11.05% |
| #7 | **Log-HAR (Smearing)** | -5.3984 | 20.22 | 11.22% |
| #8 | **GARCH(1,1)-t** | -5.3813 | 20.06 | 12.26% |
| #9 | **Ridge** | -5.2840 | 13.55 | 10.56% |
| #10 | **EGARCH(1,1)-t** | -5.2576 | 21.09 | 11.90% |
| #11 | **PatchTST** | -5.2237 | 28.16 | 13.76% |
| #12 | **iTransformer** | -5.0767 | 19.71 | 11.17% |

## Hypothesis H5 Decision
- **Spearman Rank Correlation between Calm and Turbulent**: `rho = +0.385` (p-value = `0.2170`).
- **Verdict**: **SUPPORTED**. Relative model performance alters substantially across market regimes. Parsimonious and linear models behave differently in calm periods compared to non-linear tree ensembles and deep sequence models during acute turbulence.