# Teaching Note: Econometric Volatility Baselines (HAR-RV, GARCH, EGARCH)

## 1. The Corsi (2009) HAR-RV Model
The Heterogeneous Autoregressive model of Realised Volatility (HAR-RV) was proposed by Fulvio Corsi (2009) based on Müller's *Heterogeneous Market Hypothesis*.
Financial markets are populated by agents with vastly different trading frequencies and horizons:
- **Intraday speculators and market makers**: React to immediate daily price fluctuations ($RV^{(d)}$).
- **Swing traders and corporate treasurers**: Rebalance over weekly horizons ($RV^{(w)}$).
- **Institutional pension funds and long-only asset managers**: Rebalance over monthly to quarterly horizons ($RV^{(m)}$).

Because long-horizon institutional flows constrain and dictate the volatility regime of short-horizon traders (while short-term volatility does not determine long-term trends), Corsi parameterized realised variance as a cascade of 3 components:
$$RV_{t, t+h} = \beta_0 + \beta_d RV_t^{(d)} + \beta_w RV_t^{(w)} + \beta_m RV_t^{(m)} + \epsilon_{t, t+h}$$
where:
$$RV_t^{(d)} = r_t^2$$
$$RV_t^{(w)} = \frac{1}{5} \sum_{i=0}^4 r_{t-i}^2$$
$$RV_t^{(m)} = \frac{1}{22} \sum_{i=0}^{21} r_{t-i}^2$$

### Why HAR-RV is Hard to Beat
Even though HAR-RV is structurally a simple linear Ordinary Least Squares (OLS) model, it reproduces the apparent **long memory** (hyperbolic decay of autocorrelation) observed in financial volatility without requiring cumbersome fractional integration (ARFIMA) estimation.

---

## 2. Duan's (1983) Smearing Estimate for Log-Vol Models
When predicting logarithmic realised volatility:
$$\hat{y}_t = \mathbb{E}[\ln(RVOL_{t, t+h}) \mid \mathcal{F}_t]$$
we must back-transform to the variance scale for risk management and QLIKE loss calculation.
By **Jensen's Inequality**, for any convex function $g(x) = \exp(2x)$:
$$\mathbb{E}[\exp(2 y)] \ge \exp(2 \mathbb{E}[y])$$
A naive back-transformation $\widehat{RV}_{\text{naive}} = \exp(2 \hat{y})$ is guaranteed to systematically **under-forecast** variance.

If residuals $e_i = y_i - \hat{y}_i$ are independent and identically distributed (with unknown non-Gaussian distribution), Duan's (1983) non-parametric **smearing factor** is:
$$S = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \exp(2 e_i)$$
The unbiased variance forecast is:
$$\widehat{RV}_t = \exp(2 \hat{y}_t) \times S$$

---

## 3. GARCH(1,1) & Multi-Step Aggregation
Bollerslev's (1986) Generalized Autoregressive Conditional Heteroskedasticity:
$$r_t = \mu + \epsilon_t, \quad \epsilon_t = \sigma_t z_t, \quad z_t \overset{\text{iid}}{\sim} \mathcal{D}(0, 1)$$
$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$
Stationarity condition: $\alpha + \beta < 1$.
The unconditional long-run variance is:
$$\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}$$

### Multi-Step Horizon Forecast ($h = 5$)
The $k$-step ahead conditional variance forecast reverts geometrically to the mean:
$$\mathbb{E}_t[\sigma_{t+k}^2] = \bar{\sigma}^2 + (\alpha + \beta)^{k-1} (\sigma_{t+1}^2 - \bar{\sigma}^2)$$
The cumulative 5-day variance forecast is the sum of expectations:
$$\hat{\sigma}_{t, t+5}^2 = \sum_{k=1}^5 \mathbb{E}_t[\sigma_{t+k}^2] = 5 \bar{\sigma}^2 + (\sigma_{t+1}^2 - \bar{\sigma}^2) \sum_{k=1}^5 (\alpha + \beta)^{k-1}$$

---

## 4. EGARCH(1,1) & The Leverage Effect
Nelson's (1991) Exponential GARCH solves two core limitations of standard GARCH:
1. Positivity is enforced automatically by modelling $\ln(\sigma_t^2) \in \mathbb{R}$, eliminating the need to constrain parameters $\omega, \alpha, \beta > 0$.
2. It explicitly accounts for the **leverage effect** (asymmetric response to good vs bad news):
$$\ln(\sigma_t^2) = \omega + \alpha (|z_{t-1}| - \mathbb{E}|z_{t-1}|) + \gamma z_{t-1} + \beta \ln(\sigma_{t-1}^2)$$
where $z_t = \epsilon_t / \sigma_t$ is the standardized innovation.
If $\gamma < 0$, negative return innovations ($z_{t-1} < 0$) increase future volatility significantly more than positive return innovations ($z_{t-1} > 0$) of the same magnitude.

---

## 5. Hypothesis Testing: The Diebold-Mariano Test
To test whether Model A significantly outperforms Model B:
Let $d_t = L(y_t, \hat{y}_{t, A}) - L(y_t, \hat{y}_{t, B})$ denote the loss differential at day $t$ (e.g. QLIKE loss difference).
We test $H_0: \mathbb{E}[d_t] = 0$ against $H_1: \mathbb{E}[d_t] \neq 0$.
The test statistic is:
$$\text{DM} = \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d}) / T}} \overset{d}{\to} \mathcal{N}(0, 1)$$
Because our target horizon is $h=5$, consecutive forecast errors share 4 overlapping days and exhibit an $\text{MA}(4)$ structure. We MUST estimate the long-run variance $\hat{V}(\bar{d})$ using the **Newey-West (1987)** spectral estimator with lag truncation $q = h - 1 = 4$:
$$\hat{V}(\bar{d}) = \hat{\gamma}_0 + 2 \sum_{j=1}^q \left(1 - \frac{j}{q + 1}\right) \hat{\gamma}_j$$
where $\hat{\gamma}_j$ is the sample autocovariance of $d_t$ at lag $j$.
