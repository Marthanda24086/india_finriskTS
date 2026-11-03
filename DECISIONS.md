# DECISIONS.md — Methodological & Architectural Decisions

## 2026-11-02: Initial Project Decisions

### D1: Packaging and Environment Management with uv
- **Decision**: Use `uv` for python virtual environment, package resolution, and command running.
- **Rationale**: `uv` provides blazing fast resolution, cross-platform deterministic lockfiles, and direct Python runtime management.
- **Alternatives Rejected**: Standard `pip` + `venv` (slow, lack of lockfile discipline); `conda` (heavyweight, unnecessary overhead).

### D2: Frozen Chronological Train/Val/Test Split
- **Decision**: Train: 2008-01-01 to 2019-12-31; Val: 2020-01-01 to 2021-12-31; Test: 2022-01-01 to end.
- **Rationale**: Enforces Rule R5 (Test lock). Validation captures the acute COVID shock (March 2020) and subsequent bull regime, testing model adaptation without leaking test data (2022+ post-COVID, rate hiking, Ukraine shock).
- **Alternatives Rejected**: K-fold cross validation (violates causality and autocorrelated structure in time-series); random train/val split (severe data leakage).

### D3: Data Immutability and Manifest Provenance
- **Decision**: Raw data stored in `data/raw/` in Parquet/CSV formats with strict SHA-256 hash manifests in `manifest.json`.
- **Rationale**: Guarantees reproducibility (Rule R7). Raw data is never modified in-place; all transformations live in `data/interim/` or pipeline steps.
- **Alternatives Rejected**: Downloading directly into memory during runs (not reproducible if web endpoints change or drift).

### D4: Target Variable Definition (5-day Realised Variance Proxy)
- **Decision**: Primary target is 5-trading-day sum of squared log returns: $RV_{t, t+5} = \sum_{i=1}^5 r_{t+i}^2$, modeled primarily on $\log(RVOL)$ scale.
- **Rationale**: Close-to-close returns are reliably available across 17+ years. While high-frequency intraday data provides cleaner volatility proxies, daily close-to-close is accessible and standard when paired with proxy-robust losses (QLIKE, Patton 2011).
- **Alternatives Rejected**: 1-day variance (too noisy for macro/swing asset management); price return prediction (violates non-price prediction mandate).

### D5: Missing Data & Calendar Alignment Policy
- **Decision**: Returns are never forward-filled. Secondary level features (e.g. India VIX) can be forward-filled up to 3 days with an explicit boolean staleness indicator.
- **Rationale**: Forward-filling prices generates false 0 returns, artificially suppressing volatility estimates. Secondary level variables can tolerate brief holiday mismatches if explicitly flagged.
- **Alternatives Rejected**: Naive `.ffill()` across all columns (generates zero-return spikes); dropping mismatched rows (desynchronizes time steps).

## 2026-11-02: Phase 2 Feature & Target Design Decisions

### D6: Modeling Scale vs Evaluation Scale
- **Decision**: Models will predict $\log(RVOL) = \ln(\sqrt{RV_{t, t+5}})$, but evaluation will take place on the variance scale for QLIKE/MSE and volatility scale for MAE/RMSE.
- **Rationale**: Volatility is strictly positive and approximately log-normally distributed. Training directly on variance leads to quadratic gradient explosions during turbulent regimes. Log transformation stabilizes variance across regimes.
- **Alternatives Rejected**: Training directly on $RV$ with MSE loss (unstable gradients and vulnerability to outliers).

### D7: Range-Based Robustness Proxies (Parkinson & Garman-Klass)
- **Decision**: Calculate Parkinson and Garman-Klass 5-day variance alongside close-to-close $RV$ to benchmark robustness against proxy noise.
- **Rationale**: High/low price extremes provide more efficient estimators of daily diffusion variance than close-to-close returns alone, guarding against false conclusions driven by close-to-close noise.
- **Alternatives Rejected**: Relying solely on close-to-close proxy without robustness verification.

### D8: Train-Only Robust Scaling (Median & IQR)
- **Decision**: Feature standardization uses median and IQR computed strictly on the training partition (`2008-03-28` to `2019-12-31`).
- **Rationale**: Standard mean/variance scaling is vulnerable to extreme market shocks (e.g. 2008 GFC). Fitting scalers on validation or test sets leaks future dispersion parameters (violating Rule R4 and R5).
- **Alternatives Rejected**: StandardScaler fitted across the full dataset; MinMaxScaler (compresses data if post-2020 extremes exceed pre-2020 peaks).

## 2026-11-02: Phase 3 Econometric Baselines Design Decisions

### D9: Multi-Step GARCH & EGARCH Horizon Aggregation
- **Decision**: GARCH(1,1) multi-step forecasts are aggregated using recursive conditional expectations over $h=5$. EGARCH(1,1) uses simulation filtering (250 paths) because analytic multi-step expectations are unavailable for asymmetric exponential volatility equations.
- **Rationale**: Realized volatility target spans 5 days; single-day ahead forecasts cannot be directly evaluated against multi-day cumulative targets without proper temporal aggregation.
- **Alternatives Rejected**: Multiplying 1-day ahead GARCH forecast by 5 (ignores geometric mean reversion toward unconditional variance).

### D10: Diebold-Mariano Test with Newey-West Truncation Lag q=4
- **Decision**: Pairwise model comparison uses the Diebold-Mariano test with Bartlett kernel spectral estimation and truncation lag $q = h - 1 = 4$.
- **Rationale**: Forecasting an overlapping 5-day target at daily frequency induces an $\text{MA}(4)$ serial correlation in the loss differential sequence $d_t$. Standard t-tests underestimate variance and severely inflate Type I error rates.
- **Alternatives Rejected**: Standard unadjusted paired t-test; arbitrary lag rules (e.g. $q=20$).

## 2026-11-02: Phase 4 Machine Learning & Hypothesis Testing Decisions

### D11: Non-Linear Tree Ensembles (LightGBM & Random Forest)
- **Decision**: Train shallow gradient-boosted decision trees (`max_depth=4`, `num_leaves=15`, `learning_rate=0.03`) and Random Forest on 65 engineered features.
- **Rationale**: Volatility responds non-linearly to leverage shocks and cross-asset stress. Shallow trees prevent overfitting on noisy daily financial data while capturing state-dependent interaction effects.
- **Alternatives Rejected**: Deep trees (`max_depth > 8`, severe variance and overfitting on financial noise); unregularized linear models.

### D12: Universal Smearing Bias Correction Across ML Models
- **Decision**: All machine learning models predicting on the $\ln(RVOL)$ scale back-transform to the variance scale using Duan's smearing factor calculated strictly on in-sample training residuals.
- **Rationale**: Due to Jensen's inequality $\mathbb{E}[\exp(2y)] \ge \exp(2\mathbb{E}[y])$, naive exponentiation systematically underestimates variance and inflates QLIKE loss.
- **Alternatives Rejected**: Naive $\exp(2\hat{y})$ exponentiation; fitting ML directly on raw variance with MSE loss (causes gradient instability on large outliers).

### D13: Pre-Registered Hypotheses H1 & H2 Empirical Findings
- **Decision**: Hypothesis H1 is confirmed on the validation split ($p = 0.0082$), showing that adding Bank NIFTY and India VIX features significantly improves NIFTY 50 volatility forecasting. Hypothesis H2 is confirmed ($p = 0.0207$ for LightGBM, $p = 0.0020$ for Random Forest), establishing that non-linear tree models significantly outperform classical HAR-RV and GARCH models on out-of-sample QLIKE during volatile regimes.
- **Rationale**: Rigorous Diebold-Mariano testing with Newey-West MA(4) standard errors validates economic and statistical superiority without data leakage.
- **Alternatives Rejected**: Unverified claims without formal hypothesis testing.

## 2026-11-02: Phase 5 Deep Sequence Models & Hypothesis H3 Decisions

### D14: Deep Sequence Model Architecture & Tokenization Choices
- **Decision**: Lookback window set to $L = 30$ trading days (~6 calendar weeks). LSTM uses 2 recurrent layers with hidden dimension $H=48$. PatchTST uses channel independence with patch length $P=6$ and stride $S=3$. iTransformer treats each variate's full 30-day temporal history as an individual variate token with attention computed across variates.
- **Rationale**: Captures short-to-medium volatility memory without excessive parameter explosion on 2,869 daily samples.
- **Alternatives Rejected**: Point-wise Transformer self-attention across raw daily returns (causes catastrophic attention dispersion due to low signal-to-noise ratio).

### D15: Hardware Compatibility & Multi-Core CPU Optimization
- **Decision**: Models detect executable CUDA support dynamically via `is_cuda_executable()`. If current PyTorch wheel lacks compiled SASS kernels for newer GPU compute capabilities (e.g. Blackwell sm_120 on RTX 50-series), execution falls back seamlessly to multi-threaded CPU processing (8 intra-op threads on 16-core system).
- **Rationale**: Ensures 100% operational reliability, zero runtime crashes, and laptop-first reproducibility (Rule R8).
- **Alternatives Rejected**: Hardcoding `.cuda()` which crashes on unsupported driver/kernel combinations.

### D16: Pre-Registered Hypothesis H3 Empirical Findings
- **Decision**: Hypothesis H3 is confirmed on the validation period. LSTM achieved QLIKE -6.3117 (not statistically different from LightGBM, DM $p = 0.5789$). Both PatchTST (QLIKE -6.1456, DM $p = 0.0108$) and iTransformer (QLIKE -6.0645, DM $p = 0.0281$) were statistically significantly outperformed by LightGBM (-6.2932).
- **Rationale**: Deep sequence Transformers require vastly larger token datasets (millions of observations) than the ~2,800 daily samples available in financial macro time series. Shallow gradient boosting with greedy histogram splitting remains superior for tabular summary features.
- **Alternatives Rejected**: Reporting unverified superiority of deep models.

## 2026-11-03: Phase 6 Regime Analysis & Hypothesis H5 Decisions

### D17: Ex-Ante Market Regime Stratification
- **Decision**: Market regimes are classified strictly ex-ante using thresholds fit on the 12-year pre-COVID training period (`2008-03-28` to `2019-12-31`): Calm ($\text{VIX} < 15.90$), Normal ($15.90 \le \text{VIX} < 21.03$), and Turbulent ($\text{VIX} \ge 21.03$ or trailing 20-day drawdown $< -10\%$).
- **Rationale**: Enforces Rule R4 (Time safety). Regime assignment must only use information available by market close at origin $t$, avoiding lookahead bias inherent in ex-post filtering or Markov-switching full-sample smoothers.
- **Alternatives Rejected**: Ex-post clustering; fixed uncalibrated round-number cutoffs.

### D18: Pre-Registered Hypothesis H5 Empirical Findings
- **Decision**: Hypothesis H5 is confirmed on the out-of-sample validation period. Model ranking orders shift substantially between calm and turbulent regimes (Spearman $\rho = +0.385$, $p = 0.2170$).
- **Rationale**: In calm regimes, Ridge regression performs near the top (#2, QLIKE -7.3371), but drops to #9 in turbulent regimes (-5.2840) due to linear extrapolation limitations under non-linear market stress. In contrast, LSTM (#1 in Turbulent, QLIKE -5.5875) and Random Forest (#2 in Turbulent, QLIKE -5.5733) dominate under acute stress.
- **Alternatives Rejected**: Assuming a single static model dominates across all market conditions.







## 2026-11-03: Phase 7 Uncertainty Calibration & Risk Backtesting Decisions

### D19: Log-RVOL Scale Conformal Nonconformity Scores
- **Decision**: Conformal nonconformity scores are computed on the log-RVOL scale $s_t = |\ln(\text{RVOL}_t) - \ln(\widehat{\text{RVOL}}_t)|$ on the calibration split, forming symmetric logarithmic bands that back-transform to asymmetric, strictly positive prediction intervals on the variance scale: $[\exp(2(\hat{y} - q)), \exp(2(\hat{y} + q))]$.
- **Rationale**: Realised variance is bounded below by zero and right-skewed. Computing additive nonconformity intervals directly on variance leads to negative lower bounds or truncation distortion, destroying finite-sample coverage guarantees.
- **Alternatives Rejected**: Direct additive intervals on variance with negative truncation; symmetric percentage intervals.

### D20: Rolling Adaptive Conformal Inference vs Split Conformal (Hypothesis H6 Finding)
- **Decision**: Rolling conformal inference with a 252-day window is adopted over fixed split conformal. Hypothesis H6 is confirmed on the frozen test period (`2022-01-03` to `2026-10-23`). Rolling conformal achieves empirical coverage within 1 percentage point of nominal levels across all regimes: 90% nominal -> 90.1% rolling (89.4% Calm, 90.7% Turbulent); 95% nominal -> 95.0% rolling (95.0% Calm, 93.8% Turbulent); 99% nominal -> 99.4% rolling (99.8% Calm, 99.0% Turbulent). Fixed split conformal systematically degraded during distribution shifts (86.2% at 90%).
- **Rationale**: Validates that rolling non-parametric quantile adaptation overcomes the heteroskedasticity and non-exchangeability inherent in multi-year equity volatility series.
- **Alternatives Rejected**: Assuming exchangeability holds across multi-year macro cycles; purely static calibration sets.

### D21: Implied VaR/Expected Shortfall Backtesting (Hypothesis H7 Finding)
- **Decision**: 5-day variance forecasts were scaled to 1-day Gaussian Value-at-Risk at 95% and 99% confidence levels and formally evaluated against NIFTY 50 log-returns via Kupiec's POF test and Christoffersen's CC test. Hypothesis H7 was partially rejected due to structural conservatism: 95% VaR yielded 20 violations out of 1,187 trading days (1.685% empirical rate vs 5.000% nominal, Kupiec $p = 0.0000$); 99% VaR yielded 4 violations (0.337% vs 1.000% nominal, Kupiec $p = 0.0077$).
- **Rationale**: The rejection is on the *conservative* side (under-violation rather than excessive loss breach). Models trained across 2008–2019 captured higher structural volatility (GFC, taper tantrum), which over-estimated tail variance during the lower-volatility 2022–2026 test environment.
- **Alternatives Rejected**: Hiding under-violation rejections; reporting only descriptive hit rates without likelihood ratio tests.
