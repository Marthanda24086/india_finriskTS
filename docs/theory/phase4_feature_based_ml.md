# Teaching Note: Feature-Based Machine Learning for Volatility Forecasting

## 1. Multicollinearity in Multi-Horizon Financial Features
In Phase 2, we engineered 65 distinct features spanning lags, rolling volatilities (5, 10, 20, 30, 60 days), EWMA spans, drawdown, and cross-asset interactions.
While these features provide rich temporal context, they are **highly collinear**:
$$\text{Corr}(\text{vol\_roll\_std\_20d}, \text{vol\_roll\_std\_30d}) > 0.95$$

In unconstrained Ordinary Least Squares (OLS), the parameter covariance matrix is:
$$\text{Var}(\hat{\beta}) = \sigma^2 (X^T X)^{-1}$$
When feature columns are collinear, the eigenvalues of $X^T X$ approach zero, the condition number $\kappa(X^T X)$ explodes, and estimated coefficients $\hat{\beta}$ exhibit extreme variance and erratic sign flips.

---

## 2. Regularized Linear Models

### 2.1 Ridge Regression ($L_2$ Regularization, Hoerl & Kennard 1970)
Ridge adds a quadratic penalty on coefficient magnitudes:
$$\min_{\beta} \frac{1}{2N} \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2$$
The analytical solution is:
$$\hat{\beta}_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T y$$
Adding $\alpha I$ strictly bounds the smallest singular value away from zero, stabilizing matrix inversion and shrinking collinear features smoothly toward each other.

### 2.2 Lasso Regression ($L_1$ Regularization, Tibshirani 1996)
Lasso penalizes absolute coefficient values:
$$\min_{\beta} \frac{1}{2N} \|y - X\beta\|_2^2 + \alpha \|\beta\|_1$$
Because the $L_1$ norm has corners on coordinate axes, solutions often hit the axes directly, setting uninformative or redundant feature coefficients strictly to zero (automatic feature selection).

### 2.3 ElasticNet (Zou & Hastie 2005)
Lasso suffers when features are highly correlated: it arbitrarily selects one feature from a collinear group and drops the rest.
ElasticNet combines both penalties:
$$\min_{\beta} \frac{1}{2N} \|y - X\beta\|_2^2 + \alpha \left( \rho \|\beta\|_1 + \frac{1 - \rho}{2} \|\beta\|_2^2 \right)$$
The quadratic term ensures the "grouping effect" (collinear features enter the model together), while the linear term enforces sparsity.

---

## 3. Tree Ensembles: Random Forest & LightGBM

### 3.1 Why Trees in Volatility Forecasting?
Linear models assume additive, monotonic effects:
$$\mathbb{E}[y \mid X] = \sum \beta_j X_j$$
Financial market dynamics are non-linear and state-dependent. For example:
- A spike in India VIX when NIFTY 50 is trending upward has a vastly different volatility impact than when NIFTY 50 is experiencing severe negative drawdown.
- Decision trees recursively partition the feature space into hyper-rectangles:
$$f(x) = \sum_{m=1}^M c_m \mathbb{I}_{\{x \in R_m\}}$$
naturally capturing high-order non-linear interactions without requiring hand-crafted polynomial terms.

### 3.2 Gradient Boosted Decision Trees (LightGBM, Ke et al. 2017)
LightGBM builds an additive ensemble sequentially:
$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$
where $h_m(x)$ is a shallow regression tree fit to the negative gradient of the loss function:
$$g_i = \left. \frac{\partial L(y_i, \hat{y}_i)}{\partial \hat{y}_i} \right|_{\hat{y}_i = F_{m-1}(x_i)}$$
Key algorithmic advantages:
- **Histogram-based split finding**: Bins continuous features into discrete buckets, speeding up training by orders of magnitude.
- **Leaf-wise tree growth**: Splits the leaf that produces the greatest loss reduction, achieving lower loss for a fixed tree depth than level-wise growth.

---

## 4. Smearing Correction in ML Pipelines
Regardless of model architecture (Ridge or LightGBM), when the model is trained on the log scale:
$$\hat{y}_t = \widehat{\ln(RVOL_{t, t+5})}$$
unbiased conversion to the variance scale requires Duan's (1983) smearing factor:
$$S = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \exp(2 e_{i, \text{train}}), \quad \text{where } e_{i, \text{train}} = y_{i, \text{train}} - \hat{y}_{i, \text{train}}$$
$$\widehat{RV}_t = \exp(2 \hat{y}_t) \times S$$
This correction is computed **strictly on training residuals** to prevent any data leakage.

---

## 5. Formal Hypothesis Testing Protocol

### Testing H1: Cross-Asset Information
We train models under three nested feature configurations:
1. **$\mathcal{F}_1$ (NIFTY 50 Only)**: Target lagged returns, rolling vols, semivariance, drawdown (44 features).
2. **$\mathcal{F}_2$ (NIFTY + Bank NIFTY)**: Adding Bank NIFTY returns, rolling correlation, covariance, and beta (52 features).
3. **$\mathcal{F}_3$ (Full Multivariate)**: Adding India VIX levels, differences, VIX-to-realised ratio, and Volatility Risk Premium spread (65 features).
- **H1 Criterion**: Out-of-sample validation QLIKE must decrease: $\text{QLIKE}(\mathcal{F}_3) < \text{QLIKE}(\mathcal{F}_1)$, with Diebold-Mariano test $p < 0.05$.

### Testing H2: ML vs. Econometrics
- Compare the best ML model against Phase 3 baseline winner **HAR-RV (Variance)**.
- Compute loss differentials $d_t = \text{QLIKE}_{\text{HAR}, t} - \text{QLIKE}_{\text{ML}, t}$.
- Run Diebold-Mariano test with Newey-West spectral variance ($q=4$).
- **H2 Criterion**: LightGBM / Ridge achieves lower QLIKE than HAR-RV overall, but we examine regime-specific performance (turbulent vs calm).
