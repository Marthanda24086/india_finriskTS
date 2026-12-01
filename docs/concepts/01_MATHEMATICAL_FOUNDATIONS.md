# 01 — MATHEMATICAL FOUNDATIONS

Everything later in this documentation — GARCH, HAR, ridge, attention, conformal intervals —
is built from the six ideas in this file. Each section follows the same shape: intuition →
formulation → worked number → where it appears in IndiaFinTS-Risk → exercise.

Prerequisite for: all other `concepts/` documents.

---

## 1. Functions, sequences and summations

### 1.1 Intuition
A time series is a sequence: a function from an index (trading day) to a number (price,
return, variance). Almost every quantity in this project is a finite sum over a moving window.

### 1.2 Formulation
A sequence $\{x_t\}_{t=1}^{T}$. The **rolling window sum** of width $w$ at $t$:

$$
S_w(t) \;=\; \sum_{i=0}^{w-1} x_{t-i},
\qquad\text{and the mean}\qquad
\bar x_w(t) \;=\; \frac{1}{w} S_w(t).
$$

Two identities you will use constantly:

$$
\sum_{t=1}^{T}\big(x_t - \bar x\big) = 0,
\qquad
\sum_{t=1}^{T}\big(x_t-\bar x\big)^2 = \sum_{t=1}^T x_t^2 - T\bar x^2 .
$$

### 1.3 Worked example
Five daily squared returns: $x = (4,1,9,0,4)\times10^{-4}$.

- $S_5 = 18\times10^{-4}$, $\bar x_5 = 3.6\times10^{-4}$.
- Sample variance with $n-1$: $\frac{1}{4}\sum (x_i-\bar x)^2 = \frac{1}{4}(0.16+6.76+29.16+12.96+0.16)\times10^{-4} = 12.3\times10^{-4}$.

That number, $12.3\times 10^{-4}$, is a *daily* variance; annualised volatility is
$\sqrt{12.3\times10^{-4}\cdot252}\approx 0.557 = 55.7\%$. This is exactly what
`build_volatility_features` produces in `vol_roll_std_5d` and `vol_roll_ann_5d`.

### 1.4 In this project
`features/volatility.py`:
```python
feats[f"{prefix}_past_rv_{w}d"] = (returns**2).rolling(window=w).sum()   # a window sum
feats[f"{prefix}_roll_std_{w}d"] = returns.rolling(window=w).std()        # ddof=1 by default
```
`targets/realised_volatility.py::compute_future_sum` is the *forward* version of the same sum:
$S^{(f)}_h(t)=\sum_{i=1}^{h}x_{t+i}$.

### 1.5 Exercise
Compute `vol_past_rv_5d` and `vol_roll_std_5d` by hand for the five returns
$r=(0.01,-0.02,0.005,0.0,-0.015)$ and check both against pandas. Explain why the two numbers
differ by a factor of about 5 (sum vs variance).

---

## 2. Exponential and logarithmic functions

### 2.1 Intuition
Compounding is multiplicative; addition is linear. The logarithm converts one into the other,
which is why returns, variance and volatility all live on log scales in this project.

### 2.2 Formulation
$$
\ln(ab)=\ln a+\ln b,\qquad
\ln(a^b)=b\ln a,\qquad
\frac{d}{dx}\ln x = \frac1x,\qquad
e^{\ln x}=x .
$$

**Log return**: $r_t=\ln(P_t/P_{t-1})$, so $P_T=P_0\exp(\sum_{t=1}^T r_t)$.
**Simple return**: $R_t = P_t/P_{t-1}-1$, and $r_t=\ln(1+R_t)\approx R_t - R_t^2/2$.

### 2.3 Worked example
$P_0=100$, $P_1=110$, $P_2=99$.

- $r_1=\ln 1.1=0.09531$, $r_2=\ln(99/110)=-0.10536$.
- Sum $=-0.01005$, so $\exp(-0.01005)=0.99 = 99/100$. ✔ additivity.
- Simple returns: $+10\%$ then $-10\%$ gives $0.99$, not $1.00$ — the asymmetry that log
  returns remove.

### 2.4 In this project
`data/preprocessing.py::compute_log_returns` (guards non-positive prices);
`targets/realised_volatility.py` builds `log_rvol = 0.5*log(rv)`;
every model's back-transform uses $\widehat{RV}=e^{2\hat y}\cdot s$.

Why $e^{2y}$: since $y=\ln RVOL=\tfrac12\ln RV$, inverting gives $RV=e^{2y}$.

### 2.5 Exercise
Show that a 50 % loss followed by a 100 % gain returns you to the starting price in log terms,
and compute both log returns. Then explain why `np.log(prices / prices.shift(1))` raises on a
zero price but `prices.pct_change()` silently yields `inf`.

---

## 3. Derivatives, partial derivatives, gradients

### 3.1 Intuition
A derivative tells you how much the output moves when you nudge one input. With many inputs,
you need one derivative per input — the gradient — and optimisation is the art of walking
downhill on that surface.

### 3.2 Formulation
$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h},
\qquad
\frac{\partial f}{\partial x_i} = \text{slope along axis } i,
\qquad
\nabla f = \left(\frac{\partial f}{\partial x_1},\dots,\frac{\partial f}{\partial x_n}\right)^{\!\top}.
$$

**Chain rule** (the single most important rule for deep learning):
$$
\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x),
\qquad
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial w}.
$$

### 3.3 Worked example — differentiating QLIKE
With $L(y,h)=\ln h + y/h$ and $h>0$:
$$
\frac{\partial L}{\partial h} = \frac1h - \frac{y}{h^2}
= \frac{h-y}{h^2}.
$$
Setting it to zero gives $h=y$: QLIKE is minimised by the true variance. The second derivative
$2(y-h)/h^3$ at $h=y$ is positive, so it is a minimum. This is the mathematical reason the
project can use QLIKE as its ranking loss: a model is rewarded exactly for getting $h$ right,
with no scale distortion.

Also note the asymmetry: for $y/h = 2$ (under-forecast), $L=\ln h + 2$; for $y/h=0.5$
(over-forecast), $L=\ln h + 0.5$. Under-forecasting variance costs more — a property
`tests/test_returns.py::test_qlike_asymmetry` verifies.

### 3.4 In this project
- Gradient descent in `DeepVolatilityModel.fit`: `loss.backward()` builds $\nabla_\theta L$,
  `optimizer.step()` applies it.
- `np.gradient` is *not* used anywhere; all derivatives are analytic or autodiff.
- The GARCH likelihood gradient is computed numerically inside `arch`.

### 3.5 Exercise
Differentiate $L(y,h)=y/h+\ln h$ with respect to $y$ and explain what $\partial L/\partial y$
means when $y$ is an *unobserved* latent variance. (Answer direction: it tells you the
sensitivity of the loss to proxy noise, which is exactly what Patton's robustness result
neutralises.)

---

## 4. Optimisation and gradient descent

### 4.1 Intuition
We have a loss surface and want its lowest point. Closed-form solutions exist for OLS; for
everything else we iterate.

### 4.2 Formulation
Gradient descent with learning rate $\eta$:
$$
\theta_{k+1} = \theta_k - \eta\,\nabla_\theta L(\theta_k).
$$
**Adam** keeps running estimates of the first and second moments:
$$
m_k=\beta_1 m_{k-1}+(1-\beta_1)g_k,\quad
v_k=\beta_2 v_{k-1}+(1-\beta_2)g_k^2,\quad
\theta_{k+1}=\theta_k-\eta\frac{\hat m_k}{\sqrt{\hat v_k}+\epsilon},
$$
with bias correction $\hat m_k=m_k/(1-\beta_1^k)$, $\hat v_k=v_k/(1-\beta_2^k)$.

**Convexity** matters: OLS/HAR have a unique global minimum; neural networks do not.

### 4.3 Worked example
Minimise $f(\theta)=(\theta-3)^2$ from $\theta_0=0$ with $\eta=0.1$.
$f'=2(\theta-3)$. Step 1: $\theta_1 = 0 - 0.1(-6)=0.6$; step 2: $0.6+0.1\cdot4.8=1.08$;
steps converge geometrically to 3 with ratio $(1-2\eta)=0.8$. With $\eta=1.1$ the iteration
diverges — the same instability you see in GARCH when $\alpha+\beta$ approaches 1 and in
neural nets with too large a learning rate.

### 4.4 In this project
- `HarRvModel` and `LinearVolatilityModel`: closed-form (statsmodels OLS, sklearn coordinate
  descent / SVD).
- `GarchBaselineModel`: numerical MLE via `arch` (BFGS/SLSQP) with constraints
  $\omega>0,\ \alpha,\beta\ge0,\ \alpha+\beta<1$.
- `DeepVolatilityModel`: Adam, lr $10^{-3}$, weight decay $10^{-4}$, gradient-norm clipping at
  1.0, 25 epochs, batch 32.

### 4.5 Exercise
Reproduce the $\eta=0.1$ iteration in NumPy in 10 lines, then set $\eta=1.1$ and plot. Then find
the largest $\eta$ that still converges for $f(\theta)=(\theta-3)^2$. Answer: $\eta<1$.

---

## 5. Matrices, eigenvalues, decomposition

### 5.1 Intuition
A matrix is a linear map. Its eigenvectors are the directions it does not rotate; its
eigenvalues are the stretch factors. Covariance matrices encode how assets move together, and
their eigen-structure tells you which combinations of assets carry the risk.

### 5.2 Formulation
For square $A$: $Av=\lambda v$. Symmetric $A$ has real eigenvalues and an orthonormal basis of
eigenvectors, $A=Q\Lambda Q^\top$.

Decompositions used or implied in this project:
- **Cholesky**: $\Sigma=LL^\top$ (exists iff $\Sigma$ is positive definite) — used inside
  multivariate normal sampling and GARCH covariance work.
- **SVD**: $X=U\Sigma V^\top$ — the engine behind ridge regression and PCA.
- **QR**: used by least squares solvers.

**Positive (semi)definite**: $x^\top\Sigma x \ge 0\ \forall x$ ⇔ all eigenvalues $\ge 0$.
A covariance matrix must be PSD by construction; numerically it often is not, which is why
"nearest PSD" fixes exist.

### 5.3 Worked example
$$
\Sigma=\begin{pmatrix}4&3\\3&4\end{pmatrix}
\Rightarrow \lambda_{1,2} = 4\pm3 = 7,1,\quad
v_1=\tfrac{1}{\sqrt2}(1,1)^\top,\ v_2=\tfrac{1}{\sqrt2}(1,-1)^\top .
$$
Interpretation: 87.5 % of total variance ($7/8$) is in the *common* direction. Two assets with
this covariance are dominated by one factor — the equity-market factor. This is why
`cross_bank_corr_20d` carries information: when the correlation rises toward 1, diversification
collapses and index volatility rises.

### 5.4 In this project
- `cross_asset.py` computes rolling covariance, correlation and beta:
  $\beta = \mathrm{Cov}(r_{\text{nifty}}, r_{\text{bank}})/\mathrm{Var}(r_{\text{nifty}})$.
- Ridge solves $(X^\top X+\alpha I)^{-1}X^\top y$ — adding $\alpha I$ shifts every eigenvalue
  up by $\alpha$, guaranteeing invertibility. That is regularisation in one sentence.
- No PCA/eigen-decomposition is implemented yet; it is a natural upgrade for a factor-based
  volatility feature.

### 5.5 Exercise
Show that adding $\alpha I$ to $\Sigma$ adds $\alpha$ to every eigenvalue but leaves
eigenvectors unchanged. Then explain why ridge is stable when two features are nearly
collinear (eigenvalue near 0) and OLS is not.

---

## 6. Numerical stability

### 6.1 Intuition
Floating point has ~15–16 significant decimal digits (float64). Operations that subtract
nearly equal numbers or divide by near-zero quantities destroy them.

### 6.2 Formulation and failure modes in this codebase
| Hazard | Where | Mitigation present |
|---|---|---|
| $\log 0$ | `np.log(rv)` when $rv=0$ | epsilon floors: `1e-8` throughout |
| Division by zero variance | `beta = cov/var` | `.replace(0, np.nan)` in `cross_asset.py` |
| Zero IQR for constant features | `RobustTrainScaler.fit` | `iqr.replace(0, 1.0)` |
| Overflow in $e^{2y}$ | back-transform | predictions are bounded by data scale; `np.maximum(..., 1e-8)` after |
| Underflow in GARCH MLE | returns ~1e-3 | returns multiplied by 100 before fitting, divided by $10^4$ after |
| Ill-conditioned $X^\top X$ | ridge/lasso | self-regularising; HAR uses 3 regressors |
| Non-PSD covariance in simulation | `arch` EGARCH | internal handling |

### 6.3 Worked example
Compute `np.log(1e-20)` → `-46.05`, fine. Compute `np.exp(2*300)` → `inf`, and
`np.exp(2*(-300))` → `0.0`. A log-RVOL prediction of 300 could arise from an untrained network
on a wild input; the code guards the *output* (`np.maximum(var_preds, 1e-8)`) but not the
*input* to `exp`. Watch this if you add features with large scale.

### 6.4 Exercise
In a REPL, evaluate `(1e16 + 1) - 1e16` and `0.1 + 0.2 == 0.3`. Then find the smallest
epsilon for which `np.log(x)` returns `-inf` in float64 and relate it to the `epsilon=1e-8`
default in `compute_qlike`.

---

## 7. Summary table

| Concept | One-line use in this project | File |
|---|---|---|
| Window sums/means | rolling variance, RV, HAR components | `features/volatility.py`, `models/har.py` |
| exp/log | log returns, log-RVOL scale, back-transform | `preprocessing.py`, all models |
| Derivatives | QLIKE optimum at $h=y$; GARCH likelihood | `preprocessing.py`, `garch.py` |
| Gradient descent | LSTM/PatchTST/iTransformer training | `deep_models.py` |
| Matrices/eigen | covariance, correlation, beta, ridge stability | `cross_asset.py`, `ml_models.py` |
| Numerical stability | epsilons, rescaling, zero-variance guards | everywhere |

## 8. Where to go next

[02_PROBABILITY_AND_STATISTICS.md](02_PROBABILITY_AND_STATISTICS.md) — the probabilistic
machinery that turns these deterministic objects into estimates with uncertainty.
