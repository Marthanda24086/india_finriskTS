# 02 — PREREQUISITE MATHEMATICS

The maths this project actually uses, ranked by how much it hurts to skip. Nothing here is
optional decoration: each block lists the place in the code where it is load-bearing.

Legend: 🔴 blocking (you cannot read the code without it) · 🟠 needed to trust a result ·
🟢 needed only to extend the project.

---

## 1. 🔴 Logarithms and returns

| Concept | Why it appears |
|---|---|
| $\ln(ab)=\ln a+\ln b$ | log returns are additive in time; that is the *only* reason to use them |
| $\ln(1+x)\approx x$ for small $x$ | simple vs log returns agree to first order — explains why both are used in finance |
| $\ln$ is concave | $E[\ln X] \le \ln E[X]$ → the smearing correction exists because of this inequality |
| $\exp$ and back-transformation | models fit on $\ln RVOL$; $E[e^{2y}] \ne e^{2E[y]}$ unless you correct |

Code: `features/returns.py::compute_log_returns`, `models/har.py` (Duan smearing).

**Exercise.** For a price path $100 \to 110 \to 99$, compute simple and log returns, then show
the simple returns do not sum to the total return while the log returns do.

---

## 2. 🔴 Random variables, expectation, variance

| Concept | Why it appears |
|---|---|
| $E[X]$, $\mathrm{Var}(X)$, covariance | every target is a variance; every metric compares a forecast to a realisation |
| Independence vs uncorrelatedness | overlapping 5-day targets are correlated even if innovations are not |
| Conditional expectation $E[\cdot\mid\mathcal F_t]$ | the target is $E_t[RV_{t,t+5}]$; the filtration is "information up to 15:30 IST" |
| Law of total variance | explains why regime-conditional evaluation is not the same as overall evaluation |

Code: `targets/realised_volatility.py`, `models/evaluation.py`.

**The single most important sentence in this project:** a forecast is a conditional expectation
given $\mathcal F_t$, and R4 defines $\mathcal F_t$ as *everything known by the close of day $t$,
nothing later*. Every leakage test is a test of that sentence.

---

## 3. 🔴 Linear algebra and least squares

| Concept | Why it appears |
|---|---|
| Matrix multiplication, shapes | every model is `y = Xβ` under the hood |
| Normal equations $\hat\beta=(X^\top X)^{-1}X^\top y$ | HAR-RV is OLS in 3 regressors |
| Rank deficiency / collinearity | the 25 volatility features are nearly collinear; that is why Ridge exists |
| Eigen-decomposition | condition number, why Ridge shrinks along small-eigenvalue directions |
| Projection geometry | OLS is an orthogonal projection of $y$ onto $\mathrm{col}(X)$ |

Code: `models/har.py` (statsmodels OLS), `models/ml_models.py` (Ridge).

**Exercise.** Compute $X^\top X$ for the three HAR columns on the train split and report its
condition number. Then explain why the reported $\beta$'s are unstable to a 1-row change.

---

## 4. 🟠 Calculus and optimisation

| Concept | Why it appears |
|---|---|
| Derivative, partial derivative | MLE first-order conditions; pinball loss subgradient |
| Chain rule | backpropagation through the LSTM and both Transformers |
| Convexity | Ridge/Lasso objectives are convex → unique optimum; neural nets are not |
| Gradient descent, learning rate | Adam in `deep_models.py` |
| Lagrange multipliers / KKT | Lasso's $\ell_1$ constraint produces exact zeros |
| Numerical stability | `logsumexp`, flooring at `1e-8`, clipping |

Code: `models/ml_models.py`, `models/deep_models.py`, `data/preprocessing.py::compute_qlike`.

---

## 5. 🟠 Probability distributions

| Distribution | Where it appears |
|---|---|
| Gaussian | Gaussian VaR (F17's root cause); the assumption that fails |
| Student-t | GARCH/EGARCH innovations (`StudentsT`); fat tails |
| $\chi^2$ | Kupiec POF ($\chi^2_1$), Christoffersen CC ($\chi^2_1$, $\chi^2_2$) |
| Empirical / nonparametric | conformal prediction uses no distribution at all |
| Quantiles | conformal intervals, VaR, empirical coverage |

**Exercise.** With 1 187 test days and a 5 % VaR, the expected violation count is 59.3. Compute
the probability of observing ≤ 20 under the null. That number is the substance of the H7 verdict.

---

## 6. 🟠 Statistical inference

| Concept | Why it appears |
|---|---|
| Estimator, bias, variance, consistency | QLIKE vs MSE ranking disagreement |
| Hypothesis test, p-value, size, power | 7 hypotheses, ~12 models, dozens of DM tests |
| HAC / Newey–West standard errors | overlapping targets make OLS standard errors too small |
| Multiple comparisons | F9: no correction anywhere |
| Bootstrap, block bootstrap | the right way to get a CI for a QLIKE difference |
| Spearman rank correlation | the H5 statistic — and why it is the wrong one (F8) |

Code: `models/evaluation.py::diebold_mariano_test`, `regimes/evaluation.py`.

---

## 7. 🟠 Time-series fundamentals

| Concept | Why it appears |
|---|---|
| Stationarity, unit roots | RVOL is closer to stationary than price; log-RVOL closer still |
| Autocorrelation, partial autocorrelation | HAR's three horizons are an ACF approximation |
| Volatility clustering | the entire reason GARCH exists |
| Long memory (slowly decaying ACF of $|r|$) | HAR is a parsimonious long-memory proxy |
| Structural breaks | 2008, 2020, 2022 — the reason for a frozen split and regime analysis |

Code: `features/volatility.py`, `models/garch.py`, `models/har.py`.

---

## 8. 🟢 Volatility econometrics

ARCH → GARCH → EGARCH → GJR; persistence $\alpha+\beta$; multi-step forecasting recursions;
realised variance and why it is a better proxy than squared returns.

Full derivation: [../concepts/05_VOLATILITY_MODELLING.md](../concepts/05_VOLATILITY_MODELLING.md).

---

## 9. 🟢 Machine learning theory

Bias–variance decomposition, regularisation paths, decision-tree partitioning, gradient boosting
as functional gradient descent, why trees cannot extrapolate, cross-validation vs a frozen split.

Code: `models/ml_models.py`.

---

## 10. 🟢 Deep learning

Backpropagation, vanishing gradients, gating, attention as a soft dictionary lookup,
scaled dot-product $QK^\top/\sqrt{d}$, layer norm, positional/patch encoding.

Code: `models/deep_models.py`.

---

## 11. 🟢 Measure-theoretic niceties you do **not** need

You do not need sigma-algebras to read this repository. You need one working definition:

> $\mathcal F_t$ = the set of all values observable by 15:30 IST on day $t$.

Everything else in the leakage discussion is bookkeeping around that sentence.

---

## 12. Dependency graph of the topics

```
logs & returns ──► RV target ──► QLIKE ──► model comparison (DM)
      │                            │
      └──► volatility ──► GARCH ───┘
                 │
                 └──► HAR ──► ML ──► DL ──► transformers
                                   │
random variables ──► distributions ──► conformal ──► VaR/ES ──► backtests
                                   │
statistics ────────────────────────┴──► inference & multiplicity
```

## Minimum viable path

If you have one week: §1, §2, §3, §6 (tests), §7 (stationarity, clustering). That is enough to
read 80 % of the code and to understand every verdict in `reports/tables/`.

## Next

[03_FINANCIAL_MATHEMATICS_ROADMAP.md](03_FINANCIAL_MATHEMATICS_ROADMAP.md) — the same material
organised as a finance-first sequence.
