# Teaching Note: Market Regime Analysis and Conditional Volatility Evaluation

## 1. Non-Stationarity and Financial Market Regimes
A fundamental axiom of econometrics is that financial market time series are **non-stationary** and subject to structural breaks (Hamilton 1989).
Market participants experience distinct operational states:
1. **Calm / Low Volatility**: Characterized by steady institutional inflows, tight bid-ask spreads, low option implied volatilities (India VIX $< 15$), and mean-reverting shocks.
2. **Normal / Transition**: Typical macroeconomic cycles with periodic corporate earnings announcements, inflation prints, and moderate price swings ($15 \le \text{VIX} < 22$).
3. **Turbulent / Stress**: Acute systemic dislocations (e.g., GFC 2008, COVID crash March 2020, geopolitical escalations), where liquidity dries up, correlations spike toward 1.0, and asset returns exhibit severe jump diffusion and leverage asymmetry (India VIX $\ge 22$).

---

## 2. Ex-Ante vs. Ex-Post Regime Classification (Rule R4 Time Safety)
In academic literature, hidden Markov models (HMM) or Markov-switching GARCH are often used to identify regimes ex-post (using full-sample smoothing).
However, for practical forecasting and risk management, **regimes must be assigned strictly ex-ante**:
- The regime label at origin $t$ must be a measurable function of the filtration $\mathcal{F}_t = \sigma(\{P_s, \text{VIX}_s : s \le t\})$.
- **Thresholds must be calibrated strictly on the training partition (`2008-03-28` to `2019-12-31`)** to prevent peeking into the validation or test distribution.

### 2.1 Ex-Ante Classification Scheme
Let $q_{1/3}$ and $q_{2/3}$ denote the 33.3% and 66.7% quantiles of India VIX computed **exclusively from the 12-year pre-COVID training period**:
$$\text{Regime}_t = \begin{cases} 
\text{Calm} & \text{if } \text{VIX}_t < q_{1/3} \\
\text{Normal} & \text{if } q_{1/3} \le \text{VIX}_t < q_{2/3} \\
\text{Turbulent} & \text{if } \text{VIX}_t \ge q_{2/3} \text{ or } \text{Drawdown}_{t, 20d} < -10\%
\end{cases}$$

---

## 3. The Core Dilemma: Bias-Variance Trade-Off Across Regimes
Why should model rankings change across regimes?
- **In Calm Regimes**:
  The data-generating process is approximately linear with low innovation variance.
  High-capacity models (LightGBM, Random Forest, Transformers) suffer from **estimation variance** — fitting spurious patterns in low-noise drift. Parsimonious models with few parameters (HAR-RV, GARCH) have low variance and often achieve superior out-of-sample QLIKE.
- **In Turbulent Regimes**:
  The data-generating process experiences extreme non-linearities, volatility-of-volatility surges, and leverage feedback.
  Linear econometric models suffer from **inductive bias** (e.g. geometric decay cannot handle sudden structural volatility jumps). Non-linear models (LightGBM, Random Forest, LSTM) that exploit cross-asset signals (VIX spreads, Bank NIFTY beta) adapt rapidly.

---

## 4. Formal Hypothesis Testing: Pre-Registered Hypothesis H5
- **Hypothesis $H5$**: *Relative model rankings change across ex-ante market regimes.*
- **Evaluation Metric**:
  We compute the rank order of models according to QLIKE loss within each regime:
  $$\mathbf{r}_{\text{Calm}}, \quad \mathbf{r}_{\text{Normal}}, \quad \mathbf{r}_{\text{Turbulent}}$$
- **Statistical Falsification Criterion**:
  If a single model dominates all other models unconditionally across all three regimes (identical rank vector $\mathbf{r}_{\text{Calm}} = \mathbf{r}_{\text{Normal}} = \mathbf{r}_{\text{Turbulent}}$), or if the Spearman rank correlation $\rho_s(\mathbf{r}_{\text{Calm}}, \mathbf{r}_{\text{Turbulent}}) \approx 1.0$ ($p < 0.05$), then **$H5$ is falsified**.
  Conversely, if relative rankings invert (e.g. HAR/GARCH dominates in Calm while LightGBM/RF dominates in Turbulent), **$H5$ is confirmed**.
