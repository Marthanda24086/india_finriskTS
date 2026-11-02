# Phase 4: Hypothesis H1 Feature Set Ablation Study

Tests whether incorporating Bank NIFTY and India VIX features significantly reduces out-of-sample QLIKE.

| Feature Configuration | Features | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) |
|---|---|---|---|---|---|
| **NIFTY Only (44 feats)** | 50 | -6.2251 | 5.18 | 6.21% | 10.50% |
| **NIFTY + Bank (52 feats)** | 59 | -6.2345 | 6.58 | 6.18% | 10.97% |
| **Full Multivariate (65 feats)** | 65 | -6.2932 | 6.94 | 5.95% | 10.91% |

**Hypothesis H1 Decision**: Diebold-Mariano test between NIFTY Only and Full Multivariate: DM Statistic = `+2.646`, p-value = `0.0082`. H1 Supported.