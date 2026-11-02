# Phase 3: Econometric Baselines Out-of-Sample Performance

Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading days covering the COVID shock).

| Model | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs HAR | DM p-value |
|---|---|---|---|---|---|---|
| **HAR-RV (Variance)** | -6.2139 | 8.14 | 7.85% | 12.69% | +0.000 | 1.0000 |
| **Log-HAR (Smearing)** | -6.1556 | 8.66 | 7.65% | 12.94% | +1.106 | 0.2686 |
| **GARCH(1,1)-t** | -6.1953 | 8.59 | 7.96% | 13.18% | +0.977 | 0.3284 |
| **EGARCH(1,1)-t** | -6.1446 | 9.02 | 7.84% | 13.34% | +1.594 | 0.1110 |