# Phase 7: Conformal Prediction Coverage

**H6**: Rolling conformal prediction maintains nominal coverage across volatility regimes.

*Calibration period*: 2020-01-01 – 2021-12-31 (validation set, n≈498).  
*Evaluation period*: 2022-01-03 – 2026-10-23 (test set, n≈1,187). FROZEN per R5.

| Model | Nominal | Split Coverage | Rolling Coverage | Calm | Normal | Turbulent | q_split |
|---|---|---|---|---|---|---|---|
| HAR-RV | 90% | 86.2% | 90.1% | 89.4% | 92.2% | 90.7% | 0.8177 |
| HAR-RV | 95% | 92.2% | 95.0% | 95.0% | 95.5% | 93.8% | 0.9898 |
| HAR-RV | 99% | 98.9% | 99.4% | 99.8% | 98.5% | 99.0% | 1.5508 |

### H6 Verdict

**H6 SUPPORTED ✓**: Rolling conformal intervals achieve approximate nominal coverage (within 5 percentage-point tolerance) across Calm, Normal, and Turbulent regimes.

_Script runtime: 1.0s_
