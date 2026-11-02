# Teaching Note: Financial Returns, Stylised Facts, and Volatility Modeling

## 1. Simple Returns vs. Log Returns
Let $P_t$ denote the asset price at discrete time $t$ (closing price on day $t$).
The simple percentage return is:
$$R_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1$$

The continuously compounded (log) return is:
$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

### Why Log Returns in Quantitative Finance?
1. **Time Additivity**: Multi-period compounding is linear in log returns:
   $$r_{t, t+k} = \ln\left(\frac{P_{t+k}}{P_t}\right) = \sum_{i=1}^k r_{t+i}$$
2. **Stationarity**: While price series $P_t$ are typically non-stationary $I(1)$ unit-root processes, log returns $r_t$ are generally stationary $I(0)$.
3. **Symmetry & Support**: Simple returns are bounded below by $-100\%$ ($P_t \ge 0$), introducing severe positive skewness over longer horizons. Log returns map $(0, \infty)$ to $(-\infty, \infty)$.
4. **Taylor Approximation**: For small price movements, $\ln(1+x) \approx x$, so $r_t \approx R_t$.

---

## 2. The 6 Stylised Empirical Facts of Asset Returns
Decades of empirical studies (Cont 2001) across global and Indian equity markets confirm universal properties:

1. **Absence of Linear Autocorrelation**:
   $$\text{Corr}(r_t, r_{t-k}) \approx 0 \quad \text{for } k \ge 1$$
   Markets are weak-form efficient; directional price returns cannot be easily predicted by simple autoregression.
2. **Volatility Clustering**:
   $$\text{Corr}(|r_t|, |r_{t-k}|) > 0, \quad \text{Corr}(r_t^2, r_{t-k}^2) > 0 \quad \text{for large } k$$
   "Large changes tend to be followed by large changes, of either sign, and small changes by small changes" (Mandelbrot, 1963). Volatility is persistent and predictable.
3. **Heavy Tails (Leptokurtosis)**:
   The empirical distribution of $r_t$ exhibits excess kurtosis ($\kappa > 3$) and fatter tails than a Gaussian distribution. Extreme market moves occur far more frequently than predicted by normal curves.
4. **Gain/Loss Asymmetry and Leverage Effect**:
   Negative price shocks generate a significantly larger increase in volatility than positive price shocks of the same magnitude (Black 1976).
5. **Slow Decay of Absolute/Squared Return Autocorrelation**:
   The autocorrelation function $\rho(|r_t|, |r_{t-k}|)$ decays hyperbolically rather than exponentially, mimicking long memory.
6. **Aggregational Gaussianity**:
   As the return aggregation period increases (e.g. from 1-day to 1-month or 1-year), the distribution of returns approaches Gaussianity (Central Limit Theorem).

---

## 3. Realised Variance & The Patton (2011) QLIKE Loss
Volatility is latent (unobservable). Daily proxy for 5-day variance is:
$$RV_{t, t+5} = \sum_{i=1}^5 r_{t+i}^2$$
Because $RV$ is an imperfect proxy with measurement noise, evaluating variance forecast $\hat{h}_t$ using MSE:
$$\text{MSE} = (RV - \hat{h})^2$$
can yield incorrect model rankings when the proxy contains noise.

Patton (2011) proved that **QLIKE** (Quasi-Likelihood) is strictly robust to proxy noise:
$$\text{QLIKE}(RV, \hat{h}) = \frac{RV}{\hat{h}} - \ln\left(\frac{RV}{\hat{h}}\right) - 1 \equiv \ln(\hat{h}) + \frac{RV}{\hat{h}}$$
Properties of QLIKE:
- Asymmetric penalty: heavily penalizes under-forecasting volatility ($\hat{h} \ll RV$), which is vital for financial risk management (under-estimating risk leads to capital inadequacy).
- Scale invariant with respect to proportional errors.
