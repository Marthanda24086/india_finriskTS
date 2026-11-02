# Teaching Note: Feature Engineering, Volatility Targets, and Leakage Prevention

## 1. The Target Horizon and Time Causality
In this framework, our goal is to forecast market volatility over a 5-trading-day horizon ($h = 5$).
Let $t$ denote the forecast origin — precisely 15:30 IST on trading day $t$ when the National Stock Exchange of India (NSE) equity session closes.

### 1.1 Realised Variance Proxy
Since intraday tick data across the full 17-year history (2008–2026) is not publicly available, we define the primary close-to-close realised variance target as:
$$RV_{t, t+5} = \sum_{i=1}^5 r_{t+i}^2$$
where $r_{t+i} = \ln(P_{t+i} / P_{t+i-1})$ is the daily log return.
The corresponding realised volatility is:
$$RVOL_{t, t+5} = \sqrt{RV_{t, t+5}}$$
and the logarithmic realised volatility is:
$$y_t = \ln(RVOL_{t, t+5}) = \frac{1}{2} \ln(RV_{t, t+5})$$

### 1.2 Range-Based Robustness Proxies (Parkinson & Garman-Klass)
To test whether our modeling results are robust to the noise inherent in close-to-close squared returns, we also calculate the Parkinson (1980) range-based volatility proxy:
$$RV_{\text{Parkinson}, t, t+5} = \sum_{i=1}^5 \frac{(\ln(H_{t+i}) - \ln(L_{t+i}))^2}{4 \ln(2)}$$
where $H_t$ and $L_t$ are the daily high and low prices.

---

## 2. Feature Architecture and Financial Rationale

Every feature in IndiaFinTS-Risk is grounded in empirical asset pricing and time-series econometrics:

1. **Autoregressive Volatility & Long Memory (Corsi 2009 HAR-RV logic)**:
   - Rolling standard deviations over 5, 10, 20, 30, and 60 trading days capture daily, weekly, monthly, and quarterly volatility components.
   - EWMA (Exponentially Weighted Moving Average) with $\lambda$ spans of 10, 20, and 60 days captures decaying volatility memory.

2. **Asymmetry & Leverage Effect (Black 1976)**:
   - Downside semivariance:
     $$SV_t^- = \frac{1}{N} \sum_{i=0}^{N-1} r_{t-i}^2 \cdot \mathbb{I}_{\{r_{t-i} < 0\}}$$
     Downside negative shocks generate higher future volatility than upside shocks.

3. **Implied-Realised Volatility Spreads**:
   - India VIX is quoted as an annualized percentage implied volatility: $\sigma_{\text{VIX}}$.
   - Converting to an approximate daily variance: $v_{\text{VIX}} = (\sigma_{\text{VIX}} / 100)^2 / 252$.
   - The volatility risk premium (VRP) proxy: $VRP_t = \sigma_{\text{VIX}, t} - RVOL_{t-21, t}$ measures the premium option sellers demand for bearing jump risk.

4. **Cross-Asset Spillover**:
   - Banking sector (NIFTY Bank) accounts for over 30% of NIFTY 50 index weight and is the primary credit and liquidity conduit in the Indian economy.
   - Rolling 20-day and 60-day correlation and beta between NIFTY 50 and NIFTY Bank capture systemic financial stress.

---

## 3. The 5 Leakage Vectors in Financial Machine Learning

Data leakage is the single most common reason why published quantitative models fail catastrophically in production:

1. **Temporal Lookahead (Future into Past)**:
   Features at origin $t$ must strictly use data $\le t$. An inadvertent `.rolling(window).mean()` centered on $t$, or unlagged target components, leaks future prices.
2. **Preprocessing Peeking (Train-Val-Test Contamination)**:
   Fitting standardizers, min-max scalers, or robust scalers on the entire dataset (or using test-set quantiles) leaks global distribution parameters into training samples. Scalers must be fit strictly on the frozen training period (`2008-01-01` to `2019-12-31`).
3. **Target Horizon Contamination**:
   The information set of features $\mathcal{F}_t = \sigma(\{P_s : s \le t\})$ must have a null intersection with the target set $\mathcal{Y}_t = \sigma(\{P_{t+1}, \dots, P_{t+5}\})$.
4. **Calendar Alignment Shuffling**:
   Reindexing, filling, or merging covariates must never look forward in time (no `.bfill()`, no lookahead interpolation).
5. **Autocorrelation Overlap**:
   Because the target horizon is $h=5$ days, consecutive daily forecast targets $RV_{t, t+5}$ and $RV_{t+1, t+6}$ share 4 days of common returns ($t+2, t+3, t+4, t+5$). This induced MA(4) error structure requires Newey-West or clustered standard errors when evaluating statistical significance.
