# 03 — LITERATURE REVIEW

> **Citation discipline (R1).** Every reference below is a paper or document I am confident exists, with
> the venue I believe it appeared in. arXiv IDs are given where the paper is (or was) a preprint; those
> are labelled. **Where I am not certain of a bibliographic detail, it is marked `[verify]`** rather than
> guessed. Verify each `[verify]` in the source before putting it in a submitted document.
>
> Access date for web documentation: **4 November 2026**.

---

## 1. How to read this file

Each section gives: the core papers, what each established, and **what it means for IndiaFinTS-Risk** —
including where the project's design follows the literature and where it departs from it. The reading
order is at the end (§12).

---

## 2. Volatility modelling: the ARCH family

| Paper | Contribution | Relevance here |
|---|---|---|
| **Engle (1982)**, "Autoregressive Conditional Heteroscedasticity…", *Econometrica* 50(4), 987–1007 | ARCH: conditional variance depends on lagged squared shocks | the ancestor of everything in `models/garch.py` |
| **Bollerslev (1986)**, "Generalized Autoregressive Conditional Heteroskedasticity", *Journal of Econometrics* 31(3), 307–327 | GARCH(1,1): adds $\beta\sigma^2_{t-1}$ | the `GARCH` baseline |
| **Nelson (1991)**, "Conditional Heteroskedasticity in Asset Returns: A New Approach", *Econometrica* 59(2), 347–370 | EGARCH: log-variance, asymmetric leverage term | the `EGARCH` baseline; also why its multi-step forecast needs simulation |
| **Glosten, Jagannathan & Runkle (1993)**, "On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks", *Journal of Finance* 48(5), 1779–1801 | GJR: asymmetry via an indicator on negative shocks | `GJRGarchModel` — **implemented but never run in an experiment** |
| **Taylor (1986)**, *Modelling Financial Time Series*, Wiley | introduced the (G)ARCH idea independently; the "$t$-GARCH" tradition | justifies `dist="StudentsT"` |

**What this means for the project.** The GARCH family is treated as a *baseline*, correctly. But the
leverage effect is *the* stylised fact of equity volatility, and the model that captures it (GJR) is the
one the project never reports. Adding it is three lines and would strengthen the baseline set — and it
is the fairest comparator for a HAR model, since Corsi's own extensions add leverage.

---

## 3. Realised volatility and HAR

| Paper | Contribution | Relevance |
|---|---|---|
| **Andersen, Bollerslev, Diebold & Labys (2003)**, "Modeling and Forecasting Realized Volatility", *Econometrica* 71(3), 579–625 | realised variance from intraday returns is a (near-)unbiased estimator of integrated variance; long memory | the theoretical basis for using $\sum r^2$ as a target/proxy |
| **Barndorff-Nielsen & Shephard (2002)**, "Econometric Analysis of Realized Volatility and its Use in Estimating Stochastic Volatility Models", *JRSS-B* 64(2), 253–280 | realised variance theory, bipower variation, jumps | explains why $RV$ is noisy and why a *robust loss* is needed |
| **Corsi (2009)**, "A Simple Approximate Long-Memory Model of Realized Volatility", *Journal of Financial Econometrics* 7(2), 174–196 | **HAR-RV**: daily/weekly/monthly cascade reproduces long memory with 3 regressors | the project's primary baseline; `models/har.py` |
| **Corsi & Renò (2012)**, "Discrete-Time Volatility Forecasting with Persistent Leverage Effect…", *Journal of Financial Econometrics* 10(4) `[verify volume]` | HAR-with-leverage (LHAR): adds negative-return terms | the natural HAR extension the project does *not* implement, despite H1 being about extra information |
| **Bollerslev, Patton & Quaedvlieg (2016)**, "Exploiting the Errors: A Simple Approach for Improved Volatility Forecasting", *Journal of Econometrics* 192(1) `[verify]` | HARQ: use the measurement error in $RV$ as an extra regressor | an elegant upgrade path that needs no new data |
| **Hansen & Lunde (2005)**, "A Forecast Comparison of Volatility Models: Does Anything Beat a GARCH(1,1)?", *Journal of Applied Econometrics* 20(7), 873–889 | on exchange rates, GARCH(1,1) is hard to beat | the sceptical prior the project's Phase 3 result echoes |

**What this means.** Two important departures from Corsi in `HarRvModel`: the components are **means of
squared daily returns** rather than averages of realised variances (no intraday data available), and
`min_periods=1` makes the first ~22 rows use short windows (audit F15). Both are documented decisions
(`DECISIONS.md` D4), but they mean the fitted $\beta$'s are not comparable to published HAR estimates.

**The deeper point:** with only daily data, "realised variance" here is a *noisy proxy*, not the
high-frequency estimator of Andersen et al. That is precisely why Patton's robustness result matters.

---

## 4. Forecast evaluation

| Paper | Contribution | Relevance |
|---|---|---|
| **Patton (2011)**, "Volatility Forecast Comparison Using Imperfect Volatility Proxies", *Journal of Econometrics* 160(1), 246–256 | QLIKE and MSE are the only loss functions (up to affine transforms) that rank forecasts consistently when the target is a noisy proxy | **the single most important methodological citation for this project**; `compute_qlike` |
| **Diebold & Mariano (1995)**, "Comparing Predictive Accuracy", *JBES* 13(3), 253–263 | the DM test on loss differentials | `diebold_mariano_test` |
| **Newey & West (1987)**, "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix", *Econometrica* 55(3), 703–708 | HAC covariance | the Bartlett kernel at $q=h-1$ |
| **Harvey, Leybourne & Newbold (1997)**, "Testing the Equality of Prediction Mean Squared Errors", *International Journal of Forecasting* 13(2) | small-sample correction to DM | **not implemented**; would matter at $T=498$ |
| **White (2000)**, "A Reality Check for Data Snooping", *Econometrica* 68(5), 1097–1126 | controls for searching over many models | not implemented (audit F9) |
| **Hansen (2005)**, "A Test for Superior Predictive Ability", *JBES* 23(4), 365–380 | improved, less conservative reality check | not implemented |
| **Hansen, Lunde & Nason (2011)**, "The Model Confidence Set", *Econometrica* 79(2), 453–497 | identifies the *set* of models indistinguishable from the best | **the right tool for "which of 12 models are best"** — not implemented |
| **Bailey & López de Prado (2014)**, "The Deflated Sharpe Ratio", *Journal of Portfolio Management* 40(5) `[verify]` | corrects a Sharpe ratio for the number of trials | relevant to any portfolio extension |

**What this means.** The project uses the correct primary loss (QLIKE) and a correctly-specified DM test.
What it lacks is *multiplicity control* — 12 models, dozens of pairwise tests — and effect sizes with
intervals. Reporting a block-bootstrap CI alongside each DM p-value is the cheapest credible fix; an MCS
would be the rigorous one.

---

## 5. Machine learning for financial prediction

| Paper | Contribution | Relevance |
|---|---|---|
| **Breiman (2001)**, "Random Forests", *Machine Learning* 45(1), 5–32 | bagging + random feature subsets | `TreeVolatilityModel("random_forest")` |
| **Friedman (2001)**, "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics* 29(5), 1189–1232 | gradient boosting | the LightGBM lineage |
| **Chen & Guestrin (2016)**, "XGBoost", KDD | regularised, scalable boosting | named in H2 but **not implemented** |
| **Ke et al. (2017)**, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS | histogram binning, leaf-wise growth, GOSS/EFB | `TreeVolatilityModel("lightgbm")` |
| **Gu, Kelly & Xiu (2020)**, "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies* 33(5), 2223–2273 | trees and neural nets beat linear models on return prediction; gains concentrated in interactions | the strongest published precedent for the project's H2 finding |
| **Lundberg & Lee (2017)**, "A Unified Approach to Interpreting Model Predictions", NeurIPS | SHAP | not implemented; listed as a Priority-3 upgrade |

**What this means.** The H2 result (trees beat a linear HAR; linear ML does not) is consistent with Gu,
Kelly & Xiu's central message: the gain from ML in finance is **non-linearity and interactions**, not
capacity. Framing H2 that way is more accurate than "ML beats econometrics".

---

## 6. Deep sequence models and Transformers

| Paper | Contribution | Relevance |
|---|---|---|
| **Hochreiter & Schmidhuber (1997)**, "Long Short-Term Memory", *Neural Computation* 9(8), 1735–1780 | gated recurrence | `LSTMVolatilityNet` |
| **Bai, Kolter & Koltun (2018)**, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271 | TCNs match/beat LSTMs on many benchmarks, with better parallelism | TCN is named in the project narrative but **not implemented** |
| **Vaswani et al. (2017)**, "Attention Is All You Need", NeurIPS, arXiv:1706.03762 | scaled dot-product / multi-head attention | `nn.TransformerEncoder` in both Transformer models |
| **Zeng, Chen, Zhang & Xu (2023)**, "Are Transformers Effective for Time Series Forecasting?", AAAI, arXiv:2205.13504 | a trivial linear model (DLinear) beats several Transformers on standard benchmarks | **the key sceptical reference for H3** |
| **Nie et al. (2023)**, "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (PatchTST), ICLR, arXiv:2211.14730 | patching + **channel independence** | `PatchTSTVolatilityNet` — **implemented without the channel-independent head** (F16) |
| **Liu et al. (2024)**, "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting", ICLR, arXiv:2310.06625 | attend across *variates*, not timesteps | `iTransformerVolatilityNet` — structurally faithful |
| **Fischer & Krauss (2018)**, "Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions", *EJOR* 270(2) | LSTMs on financial returns; gains vanish after transaction costs | a useful cautionary precedent |

**What this means.** H3's finding — sequence models do not beat boosting at this sample size — is
*exactly* what Zeng et al. predict, and is consistent with the small-data literature. The finding is
therefore credible. But because the PatchTST implementation omits channel independence, the specific
claim "PatchTST fails here" is not established; the supportable claim is about *this implementation* at
30-day context.

---

## 7. Time-series foundation models

Verified facts (model cards / papers, accessed 4 Nov 2026):

| Model | Version | Params | Context | Multivariate | Probabilistic | Licence | Paper |
|---|---|---|---|---|---|---|---|
| Chronos-2 | `amazon/chronos-2` (Oct 2025) | 120 M | 8 192 | ✅ + covariates | 9 quantiles | Apache-2.0 | arXiv:2510.15821 |
| TimesFM | 3.0 (Aug 2026) | 330 M | 15 360 | ✅ | 9 quantiles | **non-commercial v1.0** | no confirmed arXiv ID; repo cites arXiv:2310.10688 (v1) |
| TimesFM | 2.5 (Sep 2025) | 200 M | 16 k | ❌ | quantiles | Apache-2.0 | arXiv:2310.10688 (v1) |
| Moirai | 2.0-R-small (2025) | 11.4 M | ~1 680 | ❌ (independent univariate) | quantiles | **CC-BY-NC-4.0** | arXiv:2511.11698 |
| Moirai | 1.x (2024) | small/base/large | — | ✅ | mixture distribution | Apache-2.0 `[verify]` | arXiv:2402.02592 |
| Granite TTM | r2 / r2.1 | ~0.8 M–few M | 512/1024/1536 | ✅ channel-indep. | point only | Apache-2.0 | arXiv:2401.03955 |
| Sundial | `thuml/sundial-base-128m` | 128 M | 2 880 | ❌ | generative samples | Apache-2.0 | arXiv:2502.00816 |
| Chronos (v1) | T5 8M–710M | — | 512 | ❌ | sample-based | Apache-2.0 | arXiv:2403.07815 |

Benchmark context: **GIFT-Eval** (arXiv:2410.10393) is the current standard; it includes an "Econ/Fin"
domain but does not report finance separately as a headline result for any of these models.

**Financial evidence (preprints — treat as motivation, not proof):**

- *Pretrained Time-Series Foundation Models for Financial Return Forecasting*, arXiv:2606.27100 (Jun
  2026, preprint): benchmarks TimeGPT, TimesFM-2.5, Moirai-2.0, Chronos and Chronos-2 against a random
  walk on five US equities. Foundation models lead the ranking, but gains over the random walk are
  small and Diebold–Mariano significance appears in only 2 of 10 task-level comparisons.
- *Conflicting History in Foundation Model Return Forecasts*, arXiv:2610.25822 (Oct 2026, preprint):
  shortening context from 256 to 64 raises MAE for every model tested, and no configuration beats
  forecasting zero.

**What this means for IndiaFinTS-Risk.** H4 was never run (F3). When it is, the correctly framed
hypothesis is a *negative-direction* one, and the comparison must use the same 1 187 origins, the same
QLIKE and the same DM test as every other model. Two of the three best-known families carry
non-commercial licences, which must be recorded (R9).

---

## 8. Regimes, change points and Bayesian state models

| Paper | Contribution | Relevance |
|---|---|---|
| **Hamilton (1989)**, "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle", *Econometrica* 57(2), 357–384 | Markov-switching models; the filtered/smoothed distinction | the theoretical alternative to the project's rule-based `RegimeDetector` |
| **Rabiner (1989)**, "A Tutorial on Hidden Markov Models…", *Proc. IEEE* 77(2), 257–286 | forward–backward, Viterbi, Baum–Welch | the implementation reference if you build the HMM |
| **Ang & Timmermann (2012)**, "Regime Changes and Financial Markets", *Annual Review of Financial Economics* 4 | survey: regimes matter for asset allocation | justifies H5's premise |
| **Page (1954)**, "Continuous Inspection Schemes", *Biometrika* 41(1/2), 100–115 | CUSUM | not implemented |
| **Adams & MacKay (2007)**, "Bayesian Online Changepoint Detection", arXiv:0710.3742 | run-length posterior, $p(r_t=0\mid y_{1:t})$ | not implemented; the best fit for "is it changing now?" |
| **Killick, Fearnhead & Eckley (2012)**, "Optimal Detection of Changepoints with a Linear Computational Cost", *JASA* 107(500) | PELT | not implemented |
| **Bai & Perron (1998)**, "Estimating and Testing Linear Models with Multiple Structural Changes", *Econometrica* 66(1), 47–78 | multiple structural breaks with dating | the offline reference |

**What this means.** The project's regime work is descriptive and honest but is *not* the latent-state
literature it cites. Building an HMM is the standard next step, and the crucial implementation detail is
using **filtered** rather than **smoothed** probabilities (see
[../concepts/12](../concepts/12_MARKET_REGIME_DETECTION.md) §2.2). CUSUM/BOCPD would address the H7
over-coverage directly by detecting the 2022 variance-level shift.

---

## 9. Uncertainty: probabilistic forecasts and conformal prediction

| Paper | Contribution | Relevance |
|---|---|---|
| **Koenker & Bassett (1978)**, "Regression Quantiles", *Econometrica* 46(1), 33–50 | quantile regression, pinball loss | not implemented; the natural parametric baseline |
| **Gneiting & Raftery (2007)**, "Strictly Proper Scoring Rules, Prediction, and Estimation", *JASA* 102(477) | CRPS and propriety | not implemented |
| **Gneiting, Balabdaoui & Raftery (2007)**, "Probabilistic Forecasts, Calibration and Sharpness", *JRSS-B* 69(2) | calibration vs sharpness | the framework the coverage-only reporting lacks |
| **Vovk, Gammerman & Shafer (2005)**, *Algorithmic Learning in a Random World*, Springer | conformal prediction | `conformal.py` |
| **Papadopoulos et al. (2002)**, "Inductive Confidence Machines for Regression", ECML | split conformal for regression | the implemented variant |
| **Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018)**, "Distribution-Free Predictive Inference for Regression", *JASA* 113(523) | the $\lceil(n+1)(1-\alpha)\rceil/n$ correction | **implemented correctly** |
| **Angelopoulos & Bates (2023)**, "Conformal Prediction: A Gentle Introduction", *Foundations and Trends in ML* 16(4), arXiv:2107.07511 | the best modern tutorial | read this first |
| **Barber, Candès, Ramdas & Tibshirani (2023)**, "Conformal Prediction Beyond Exchangeability", *Annals of Statistics* 51(2) | weighted/approximate coverage under dependence | the theoretically correct framing for this data |
| **Gibbs & Candès (2021)**, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS, arXiv:2106.00170 | ACI: online $\alpha$-update with a drift guarantee | **the single best upgrade for the uncertainty module** |
| **Stankeviciute, Alaa & van der Schaar (2021)**, "Conformal Time-Series Forecasting", NeurIPS, arXiv:2211.11957 | conformal for multi-step time series | directly relevant to overlapping 5-day targets |

**What this means.** The implementation is faithful to Lei et al. and the rolling variant is legitimate
online inference. The *claims* overreach: exchangeability fails here, so coverage is empirical. ACI plus
a sharpness score would move H6 from "we observed 90.1 %" to "we maintain coverage under drift with a
stated interval width" — a much stronger result.

---

## 10. Risk measurement

| Paper | Contribution | Relevance |
|---|---|---|
| **Jorion (2006)**, *Value at Risk*, 3rd ed., McGraw-Hill | the standard reference | VaR background |
| **Kupiec (1995)**, "Techniques for Verifying the Accuracy of Risk Measurement Models", *Journal of Derivatives* 3(2) | POF test | `kupiec_pof_test` |
| **Christoffersen (1998)**, "Evaluating Interval Forecasts", *International Economic Review* 39(4), 841–862 | independence + conditional coverage | `christoffersen_cc_test` |
| **Acerbi & Szekely (2014)**, "Backtesting Expected Shortfall", *Risk* (Dec) | the ES backtests ($Z_1$, $Z_2$) | **not implemented**, although H7 names ES |
| **Acerbi & Tasche (2002)**, "On the Coherence of Expected Shortfall", *Journal of Banking & Finance* 26(7) | ES is coherent, VaR is not | justifies preferring ES |
| **Christoffersen (2012)**, *Elements of Financial Risk Management*, 2nd ed., Academic Press | filtered historical simulation and the practical toolkit | FHS is absent from the project |

**What this means.** Both implemented tests are correct. Three gaps matter: no ES backtest (H7's own
falsification condition), overlapping origins that invalidate the independence test, and no FHS despite
the data being available. All three are cheap.

---

## 11. Methodology and reproducibility

| Source | Contribution | Relevance |
|---|---|---|
| **López de Prado (2018)**, *Advances in Financial Machine Learning*, Wiley | purging, embargo, combinatorial purged CV | **the fix for audit F2** |
| **Bailey, Borwein, López de Prado & Zhu (2014)**, "Pseudo-Mathematics and Financial Charlatanism", *Notices of the AMS* 61(5) | the backtest-overfitting problem | the framing for the multiplicity discussion |
| **Harvey, Liu & Zhu (2016)**, "…and the Cross-Section of Expected Returns", *RFS* 29(1) | multiple-testing thresholds in finance | why a single p=0.0082 needs context |
| **Pineau et al. (2021)**, "Improving Reproducibility in Machine Learning Research", *JMLR* 22 | reproducibility checklist | the model for `06_REPRODUCIBILITY.md` |

Indian-market specifics: NSE publishes documentation for the India VIX methodology `[verify exact title
and date at nseindia.com]`. The academic literature on Indian volatility forecasting is thinner than the
US/European literature; before claiming a gap in
[04_RESEARCH_GAPS.md](04_RESEARCH_GAPS.md), search *Journal of Emerging Market Finance*, *IIMB
Management Review* and *Vikalpa* for prior work on NIFTY volatility with HAR/GARCH models `[verify]`.

---

## 12. Reading order (most valuable first)

**Week 1 — the methodological core (read these or nothing else makes sense)**
1. Patton (2011) — why QLIKE
2. Corsi (2009) — the baseline you must beat
3. Diebold & Mariano (1995) — how to claim "better"

**Week 2 — evaluation and honesty**
4. Hansen, Lunde & Nason (2011) — model confidence sets
5. López de Prado (2018), ch. 7 — purging and embargo
6. Bailey et al. (2014) — the overfitting problem

**Week 3 — uncertainty**
7. Angelopoulos & Bates (2023) — conformal, gently
8. Lei et al. (2018) — the finite-sample correction you implemented
9. Gibbs & Candès (2021) — what to build next

**Week 4 — models**
10. Zeng et al. (2023) — the DLinear scepticism
11. Nie et al. (2023) PatchTST — and check your head against theirs
12. Gu, Kelly & Xiu (2020) — why ML helps in finance

**Week 5 — regimes and risk**
13. Hamilton (1989) — the filtered/smoothed distinction
14. Adams & MacKay (2007) — online change detection
15. Acerbi & Szekely (2014) — ES backtesting

**Optional depth:** Bollerslev (1986), Nelson (1991), Andersen et al. (2003), Vaswani et al. (2017),
Barber et al. (2023).

---

## 13. How this maps onto the project's claims

| Project claim | Supported by | Caveat |
|---|---|---|
| "QLIKE is the right loss" | Patton (2011) | ✅ fully |
| "HAR is the canonical baseline" | Corsi (2009) | ✅, but the implementation departs (means, partial windows) |
| "Trees beat linear models" | Gu, Kelly & Xiu (2020) | ✅ consistent |
| "Transformers underperform here" | Zeng et al. (2023) | ⚠️ consistent, but the PatchTST implementation differs from the paper |
| "Rolling conformal maintains coverage" | Lei et al. (2018) for the formula; **not** for the guarantee | ⚠️ empirical only |
| "Regimes matter" | Ang & Timmermann (2012), Hamilton (1989) | ⚠️ premise supported, the project's *test* is weak |
| "VaR is conservative" | Kupiec (1995), Christoffersen (1998) | ✅, but overlapping origins inflate the independence rejection |

---

## Next

[04_RESEARCH_GAPS.md](04_RESEARCH_GAPS.md) — what this literature leaves open for *this* project.
