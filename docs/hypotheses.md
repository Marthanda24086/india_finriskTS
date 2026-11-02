# Hypotheses Pre-Registration (docs/hypotheses.md)

Pre-registered November 2026 before any model training or results.
Each hypothesis states a prediction, the rationale, and the specific falsification condition.

---

### H1: Cross-Asset Information
- **Prediction**: Adding India VIX and NIFTY Bank features lowers out-of-sample QLIKE for NIFTY 50 5-day volatility compared to NIFTY-only features.
- **Rationale**: Banking is ~35% weight in NIFTY 50 and leads Indian credit cycles; India VIX reflects market-wide option implied forward volatility.
- **Falsification**: The out-of-sample QLIKE of the multivariate feature model is greater than or equal to the univariate model on the test set, or the Diebold-Mariano test p-value is $\ge 0.05$.

---

### H2: Machine Learning vs. Econometrics
- **Prediction**: Tree-based (LightGBM/XGBoost) and regularized linear models on engineered features beat GARCH-family models on overall QLIKE, but not in every volatility regime.
- **Rationale**: GARCH assumes linear variance feedback with symmetric/asymmetric shocks, whereas trees capture nonlinear interaction effects across multi-horizon volatilities. In calm regimes, parsimonious GARCH may prevail.
- **Falsification**: GARCH(1,1) or EGARCH achieves lower overall test-set QLIKE than the best gradient-boosted tree model.

---

### H3: Deep Sequence Models vs. Gradient Boosting
- **Prediction**: On ~2,500 to 4,000 daily observations, deep sequence models (LSTM, PatchTST, iTransformer) do not significantly beat a well-tuned gradient boosting model (LightGBM).
- **Rationale**: Financial daily return series have low signal-to-noise ratio and relatively small sample sizes; deep models tend to overfit complex temporal representations compared to shallow trees on engineered lag/vol features.
- **Falsification**: A deep sequence model achieves statistically significant lower QLIKE (DM test $p < 0.05$) than LightGBM on the test set.

---

### H4: Time-Series Foundation Models
- **Prediction**: Zero-shot foundation models (e.g. Chronos, TimesFM, Moirai) do not outperform the best locally trained econometric/tree model on this task. Any advantage, if present, is concentrated in acute stress/high-volatility regimes.
- **Rationale**: Foundation models pre-trained on diverse general time series lack financial market-specific loss alignment (QLIKE) and asset return stylised facts (volatility clustering, leverage effect).
- **Falsification**: A zero-shot foundation model beats the best locally trained baseline on overall test QLIKE with DM test $p < 0.05$.

---

### H5: Regime-Dependent Model Performance
- **Prediction**: Relative model rankings change significantly across ex-ante market regimes (calm, trending, high-volatility stress).
- **Rationale**: In calm regimes, simple EWMA/HAR or GARCH models with low parameter variance dominate; in volatile or transitional regimes, nonlinear models and cross-asset features provide better agility.
- **Falsification**: A single model dominates all others across all defined regimes (calm, normal, turbulent) with invariant rank order.

---

### H6: Uncertainty Calibration & Conformal Prediction
- **Prediction**: Static parametric prediction intervals under-cover during high-volatility regimes; rolling and adaptive conformal intervals maintain nominal coverage ($1-\alpha$) with narrower width inflation and faster recovery post-shock.
- **Rationale**: Return innovations display heavy tails and conditional heteroskedasticity violating static Gaussian/Student-t interval assumptions.
- **Falsification**: Static Gaussian intervals achieve nominal conditional coverage ($\ge 90\%$ when nominal is 90%) across the top quintile of volatility regimes.

---

### H7: Value-at-Risk (VaR) vs. Expected Shortfall (ES)
- **Prediction**: Improved volatility forecasts improve VaR coverage, but are insufficient for accurate Expected Shortfall without estimating the conditional tail distribution (e.g., via Extreme Value Theory or quantile regression).
- **Rationale**: VaR depends only on a quantile cutoff, while ES integrates over the entire tail density; second-moment accuracy alone does not pin down higher tail shape parameters.
- **Falsification**: A Gaussian distribution scaled by accurate volatility forecasts passes both Christoffersen VaR tests and Acerbi-Szekely ES backtests during stress periods.
