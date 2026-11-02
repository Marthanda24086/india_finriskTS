# Phase 5: Deep Sequence Models Evaluation (Testing Hypothesis H3)

Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading sessions).

| Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs LightGBM | DM p-value |
|---|---|---|---|---|---|---|
| **HAR-RV (Econometric Baseline)** | -6.2139 | 8.14 | 7.85% | 12.69% | +2.313 | 0.0207 |
| **LightGBM (Tree Benchmark)** | -6.2932 | 6.94 | 5.95% | 10.91% | +0.000 | 1.0000 |
| **LSTM (2-layer, H=48)** | -6.3117 | 7.78 | 6.34% | 11.44% | -0.555 | 0.5789 |
| **PatchTST (Channel-Indep)** | -6.1456 | 12.02 | 8.45% | 14.94% | +2.548 | 0.0108 |
| **iTransformer (Variate-Attn)** | -6.0645 | 8.45 | 7.59% | 13.17% | +2.196 | 0.0281 |

**Hypothesis H3 Verdict**: SUPPORTED (On ~2,800 daily training samples, deep sequence models did not significantly beat gradient boosting).