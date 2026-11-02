# Phase 4: Machine Learning vs. Econometrics Evaluation Results

Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading sessions).

| Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs HAR | DM p-value |
|---|---|---|---|---|---|---|
| **HAR-RV (Variance) [Baseline]** | -6.2139 | 8.14 | 7.85% | 12.69% | +0.000 | 1.0000 |
| **Ridge (alpha=1.0)** | -6.1882 | 5.82 | 6.84% | 10.95% | -0.335 | 0.7375 |
| **Lasso (alpha=0.01)** | -6.2843 | 13.41 | 6.43% | 11.58% | +1.535 | 0.1249 |
| **ElasticNet (alpha=0.01)** | -6.2721 | 10.01 | 6.18% | 10.87% | +1.058 | 0.2899 |
| **Random Forest (N=200)** | -6.3134 | 4.83 | 5.97% | 10.17% | +3.085 | 0.0020 |
| **LightGBM (Full Features)** | -6.2932 | 6.94 | 5.95% | 10.91% | +2.313 | 0.0207 |