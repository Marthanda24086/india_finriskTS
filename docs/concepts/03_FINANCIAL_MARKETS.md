# 03 — FINANCIAL MARKETS

You cannot model volatility without knowing what is being traded, when, and by whom. This file
covers the instruments this project uses, the Indian market structure around them, and the risk
vocabulary that later documents assume.

---

## 1. Instruments

### 1.1 Equities and indices
An **equity** is a residual claim on a firm. An **index** is a weighted average of equities,
used as a benchmark and as the underlying for derivatives.

**NIFTY 50** — 50 large-cap NSE stocks, free-float market-cap weighted, base 1000 on
3 Nov 1995. Sector composition is heavily financials (~35 %), then IT, energy, consumer,
auto, pharma. Because it is free-float weighted, a few very large names dominate: the top 10
names are typically 55–60 % of the index. That concentration is why a single sector shock can
move index volatility.

**NIFTY Bank (BANKNIFTY)** — 12 major Indian banks, same weighting method. It is the most
liquid index derivative on NSE after NIFTY. Why it matters here: banks are the transmission
mechanism for monetary policy, credit growth and NPA cycles, so bank volatility often leads
index volatility. `cross_bank_*` features test exactly that.

### 1.2 Derivatives
- **Futures**: obligation to buy/sell at a fixed price at expiry. NIFTY futures expire weekly
  (monthly before 2019), so open interest rolls constantly.
- **Options**: the right, not the obligation. A **call** pays $\max(S_T-K,0)$, a **put**
  $\max(K-S_T,0)$.
- **Implied volatility (IV)**: the $\sigma$ that makes Black–Scholes match the observed option
  price. IV is a *forward-looking* volatility expectation plus a risk premium, and it varies by
  strike (the "smile" or "skew").

Why the project does not trade options but consumes IV: IV is the cheapest available
forward-looking variance signal. India VIX is built from it.

### 1.3 India VIX
NSE's volatility index, computed from out-of-the-money NIFTY option mid-quotes across two
near-term expiries, interpolated to a constant 30-day horizon. Roughly:

$$
\text{VIX}^2 \;\propto\; \frac{2}{T}\sum_i \frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i) \;-\; \frac{1}{T}\left(\frac{F}{K_0}-1\right)^2,
$$

the CBOE VIX-style model-free variance formula, annualised in percentage points.

Properties you must know:
- It is a **30-day annualised** implied volatility, in % (e.g. 16.86 means 16.86 %).
- It is **mean-reverting but persistent**; it spikes fast and decays slowly.
- It is **negatively correlated with equity returns** (leverage effect at the index level).
- It is a **variance swap–like** quantity, so it is not directly comparable to a 5-day realised
  volatility — hence the VRP feature needs care (see §5).

In this project India VIX is:
1. a feature (`cross_vix_level`, `cross_vix_diff_1d`, `cross_vix_diff_5d`,
   `cross_vix_log_diff_1d`, `cross_vrp_spread_20d`, `cross_vix_rv_ratio_20d`);
2. the **regime classifier** (`RegimeDetector` thresholds fitted on training quantiles).

### 1.4 Currency, commodities, bonds
Not used, but relevant context for the Indian market:

| Market | Instrument | Link to NIFTY volatility |
|---|---|---|
| FX | USD/INR | rupee depreciation → imported inflation → rate pressure → bank stress |
| Commodities | Brent crude | India imports ~85 % of its oil; a spike is an inflation shock |
| Rates | 10-year G-Sec, repo rate | discount rate for equities; drives bank NIMs |
| Bonds | corporate spreads | credit stress transmission to banks |

A credible extension is to add USD/INR and Brent as covariates — they are available daily and
causal at the 15:30 IST close if you lag them correctly (R4). See
[research/09_FUTURE_RESEARCH.md](../research/09_FUTURE_RESEARCH.md).

---

## 2. Market microstructure and the trading session

| Item | NSE equity segment |
|---|---|
| Pre-open call auction | 09:00–09:15 IST |
| Continuous trading | 09:15–15:30 IST |
| Closing price | volume-weighted average of the last 30 minutes |
| Settlement | T+1 |
| Price bands | 2 / 5 / 10 / 20 % depending on the stock; indices have no band |
| Circuit breakers | index-wide 10 / 15 / 20 % halts |

**Consequences for this project:**

1. **Only one information timestamp matters**: 15:30 IST. Any feature at origin $t$ must be
   computable from data timestamped at or before that moment (Rule R4). Overnight US closes
   (02:00 IST next day) are *future* information relative to a 15:30 origin and must be lagged
   to the next session.
2. **Close-to-close returns include the overnight gap**, which carries a large share of daily
   variance. This is why Garman–Klass and Parkinson range estimators (which use intraday
   high/low) are included as robustness proxies.
3. **The closing price is a 30-minute VWAP**, not a single trade, so it is smoother than a
   last-trade price.

---

## 3. Liquidity and its measurement

Liquidity = the ability to trade size without moving the price. Common proxies:
bid–ask spread, Amihud illiquidity $|r_t|/\text{rupee volume}$, turnover, zero-return days.

Why it matters for volatility: **illiquidity and volatility are positively coupled**. In
stressed markets spreads widen, which mechanically raises measured close-to-close variance.
This is one of the reasons a variance forecast from index data is not the same as a
* tradable* variance forecast.

`DataValidator` records zero-volume counts (1 261 days for NIFTY 50, 2 400 for NIFTY Bank) as
INFO, which is correct: an index has no traded volume of its own, so the field comes from the
constituent feed and is unreliable. Do not use it as a liquidity proxy.

---

## 4. Risk taxonomy

| Risk | Definition | Appears in this project as |
|---|---|---|
| **Market risk** | loss from price moves | the entire target |
| **Volatility risk** | loss from changes in volatility | the target's own second moment; the object being forecast |
| **Tail risk** | loss beyond a high quantile | VaR/ES pipeline |
| **Model risk** | loss from a wrong model | H2/H3 comparisons, DM tests |
| **Parameter risk** | loss from estimation error | Duan smearing, conformal intervals |
| **Systematic risk** | common factor exposure, undiversifiable | `cross_bank_beta`, index-level VIX |
| **Idiosyncratic risk** | asset-specific, diversifiable | not modelled (index-level only) |
| **Liquidity risk** | cannot exit at the quoted price | not modelled |
| **Basis risk** | hedge and exposure diverge | not modelled (no futures basis data) |
| **Regime risk** | the data-generating process changes | `regimes/` |

The distinction that matters most: this project measures **index-level variance**. It says
nothing about the cross-section of stock volatilities, correlation structure, or a portfolio's
aggregate risk beyond the index proxy.

---

## 5. The variance risk premium (VRP)

$$
\text{VRP}_t \;=\; \underbrace{\text{IV}^2_t}_{\text{risk-neutral expectation}} \;-\; \underbrace{\mathbb E_t[RV_{t,t+\tau}]}_{\text{physical expectation}} .
$$

Empirically VRP > 0 most of the time: investors pay to hedge, so implied exceeds realised. That
positive premium is the compensation earned by variance sellers, and its sign flips in crises.

**The project's implementation is a proxy, and you must know its limitations.** In
`cross_asset.py`:

```python
ann_rv_20d = target_vol_20d * np.sqrt(252.0) * 100.0
feats[f"{prefix}_vrp_spread_20d"] = vix - ann_rv_20d
```

This is $\text{VIX} - \text{trailing 20-day realised vol}$, both in annualised %. Three
mismatches:

1. **Horizon**: VIX is 30-day forward; the realised term is 20-day backward. A true VRP needs a
   forward realised expectation.
2. **Units**: both are in % and roughly comparable, but VIX is a variance-swap rate, not the
   square root of an expected variance.
3. **Risk premium vs forecast error**: this proxy mixes the premium with genuine forecast error.

It is still a useful *feature* (it measures implied-vs-recent-realised divergence, which does
predict future volatility), but it is not a clean VRP estimate. If you publish a VRP result,
say which definition you used.

---

## 6. Cross-asset relationships, and why they predict volatility

Three channels:

1. **Sector leadership.** Banks are 35 % of NIFTY 50. Bank volatility shocks raise index
   volatility almost mechanically, but the *lead* is informational: credit stress appears in
   bank prices before it appears in the broad index.
2. **Correlation regime shifts.** $\rho_{\text{nifty,bank}}$ rises in stress. High correlation
   means less diversification inside the index, so index variance is closer to the average
   constituent variance rather than lower than it.
3. **Option-implied information.** VIX aggregates the market's forward variance expectation
   plus risk aversion. It is available at 15:30 IST (NSE publishes the close), so it is
   time-safe.

H1 tests channels 1–3 jointly via a 3-way feature ablation. Its result ($p=0.0082$ on
validation) is consistent with all three, but the ablation cannot separate them. That is a
research gap: [research/04_RESEARCH_GAPS.md](../research/04_RESEARCH_GAPS.md) §2.

---

## 7. Practical notes for this repository

| Question | Answer in this codebase |
|---|---|
| Which ticker is the target? | `^NSEI` (`configs/data.yaml: instruments.target`) |
| How is VIX stored? | `indiavix_close` in the aligned panel, level, in % |
| Is VIX ever forward-filled? | Yes, up to 3 days, flagged `indiavix_close_is_stale` (its history starts 2008-03-03 and its holidays differ slightly from NIFTY's) |
| Are dividends handled? | No. `yf.download(auto_adjust=False)` → raw close prices, so index levels are price-return, not total-return. For an index this is standard for volatility work. |
| Are futures/options used directly? | No, only VIX as an aggregate |
| Is there a trading calendar? | Implicitly: the NIFTY 50 date index *is* the calendar |
| Timezone handling | `pd.to_datetime(index).tz_localize(None)` then date-only. All logic is date-based; intraday timestamps would need explicit IST handling. |

---

## 8. Exercises

1. Download NIFTY 50 and NIFTY Bank (or use the cached parquet) and compute the 60-day rolling
   correlation of daily log returns for 2008, 2017 and 2020. Explain the crisis pattern.
2. Plot India VIX against trailing 22-day realised volatility (there is already a figure:
   `reports/figures/vix_vs_realised_vol.png`). Estimate the average VRP in volatility points.
3. Compute the 5-day realised variance target for a date of your choice by hand from the price
   series and verify it against `test_targets.parquet`.
4. Explain why an index close is a 30-minute VWAP and what that implies for measured
   close-to-close variance versus a last-trade series.
