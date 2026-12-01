# 12 — MARKET REGIME DETECTION

> **Status in this project: 🟡 PARTIALLY IMPLEMENTED.** `regimes/detector.py` is a **rule-based
> quantile classifier on India VIX plus a drawdown condition**, not a probabilistic latent-state
> model. **No HMM exists anywhere in `src/`** (audit F20). This file teaches the HMM properly, then
> states exactly what the shipped code does and why the difference matters.

---

## 1. Why regimes are a modelling problem, not a labelling problem

Volatility is persistent but not stationary: it sits in calm, normal and turbulent states for
months. A model fitted on a mixture of regimes learns an *average* response and is then wrong in
every regime — too aggressive in calm, too timid in a crisis. That is precisely what Phase 6
measured: Ridge ranks #2 in calm (QLIKE −7.3371) and #9 in turbulent (−5.2840), while the LSTM and
Random Forest swap places.

Two ways to handle it:

1. **Condition on an observable proxy** (VIX above/below a threshold). Simple, transparent,
   implementable in real time. This is what the project does.
2. **Infer a latent state** with a probabilistic model. More powerful, more assumptions, and the
   version most papers use.

---

## 2. The hidden Markov model

### 2.1 Structure

- Latent state $s_t\in\{1,\dots,K\}$ follows a Markov chain:
  $$
  P(s_t=j\mid s_{t-1}=i)=A_{ij},\qquad \sum_j A_{ij}=1 .
  $$
- Observation $y_t$ is emitted from a state-dependent distribution:
  $$
  y_t\mid s_t=j \;\sim\; \mathcal N(\mu_j,\sigma_j^2)\quad\text{(Gaussian HMM)}
  $$
  or a Student-t, or (for volatility) a Gamma on $r_t^2$.
- Initial distribution $\pi_i=P(s_1=i)$.

Parameters $\theta=\{A,\mu_{1:K},\sigma^2_{1:K},\pi\}$. With $K=3$ and a Gaussian emission that is
$3+3+3+3=12$ free parameters — trivial to fit, easy to over-interpret.

### 2.2 Three quantities you must not confuse

| Quantity | Notation | Uses data | Implementable in real time? |
|---|---|---|---|
| **Filtered** | $p(s_t\mid y_{1:t})$ | up to $t$ | ✅ yes — this is what a trading system can know |
| **Predicted** | $p(s_{t+1}\mid y_{1:t})$ | up to $t$ | ✅ yes |
| **Smoothed** | $p(s_t\mid y_{1:T})$ | **the whole sample, including the future** | ❌ **no** |

This is the leakage trap of regime work. `hmmlearn`'s `.predict()` returns **smoothed** (Viterbi)
states by default. A backtest that labels 2019 as "turbulent" using information from 2021 is
look-ahead, full stop. Any honest implementation computes filtered probabilities month by month.

### 2.3 Forward algorithm (filtering)

Let $\alpha_t(j)=p(y_{1:t},s_t=j\mid\theta)$. Then

$$
\alpha_1(j)=\pi_j\,b_j(y_1),\qquad
\alpha_t(j)=b_j(y_t)\sum_{i=1}^{K}\alpha_{t-1}(i)A_{ij},
$$

with $b_j(y)=\mathcal N(y;\mu_j,\sigma_j^2)$, and
$$
p(s_t=j\mid y_{1:t})=\frac{\alpha_t(j)}{\sum_k \alpha_t(k)} .
$$

Cost $O(K^2T)$. For $K=3$, $T=4\,619$: ~42 k operations. Instantaneous.

**Log-space is mandatory.** $\alpha$ decays geometrically in $T$; with $T=4\,619$ the products
underflow float64 around day ~700. Work with $\log\alpha$ and use the log-sum-exp trick:
$$
\log\sum_i e^{a_i}=m+\log\sum_i e^{a_i-m},\qquad m=\max_i a_i .
$$

### 2.4 Backward algorithm (smoothing)

$$
\beta_T(j)=1,\qquad \beta_t(i)=\sum_{j} A_{ij}\,b_j(y_{t+1})\,\beta_{t+1}(j),
$$
$$
p(s_t=j\mid y_{1:T})=\frac{\alpha_t(j)\beta_t(j)}{\sum_k\alpha_t(k)\beta_t(k)} .
$$

### 2.5 Viterbi (most likely path)

$$
\delta_t(j)=\max_i\big[\delta_{t-1}(i)A_{ij}\big]\,b_j(y_t),
$$
with backpointers. Returns the single best state sequence rather than marginals. Viterbi is a
*max-product* computation; forward–backward is *sum-product*. For risk labelling, filtered
marginals are usually preferable because a hard path hides the uncertainty.

### 2.6 Parameter estimation: Baum–Welch (EM)

E-step: compute $\gamma_t(j)=p(s_t=j\mid y_{1:T})$ and
$\xi_t(i,j)=p(s_t=i,s_{t+1}=j\mid y_{1:T})$.
M-step:
$$
\hat A_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)},\qquad
\hat\mu_j=\frac{\sum_t\gamma_t(j)y_t}{\sum_t\gamma_t(j)},\qquad
\hat\sigma_j^2=\frac{\sum_t\gamma_t(j)(y_t-\hat\mu_j)^2}{\sum_t\gamma_t(j)} .
$$
Monotonically increases the likelihood; converges to a **local** optimum, so initialise from
quantiles of $y$ (this is what `hmmlearn` does with `init_params="stmc"` plus k-means).

---

## 3. Worked miniature example

Two states, $K=2$, with
$$
A=\begin{pmatrix}0.95&0.05\\0.10&0.90\end{pmatrix},\quad
\pi=(0.8,0.2),\quad
\mu=(0.0,0.0),\quad \sigma=(0.01,0.04).
$$
Expected sojourn in state 1: $1/(1-0.95)=20$ days; in state 2: $1/(1-0.90)=10$ days. Those match
the empirical duration of Indian calm and turbulent spells reasonably well, which is why $K=2$ or
$K=3$ is the right range and $K=6$ would be unidentifiable at this sample size.

Observe $y_1=+0.03$ (a 3 % day). Then
$$
b_1(0.03)=\frac{1}{0.01\sqrt{2\pi}}e^{-\frac12(3)^2}=39.89\times e^{-4.5}=0.443,
\qquad
b_2(0.03)=\frac{1}{0.04\sqrt{2\pi}}e^{-\frac12(0.75)^2}=9.97\times0.7548=7.53 .
$$
$$
\alpha_1=(0.8\times0.443,\ 0.2\times7.53)=(0.354,\ 1.506)\ \Rightarrow\
p(s_1\mid y_1)=(0.190,\ 0.810).
$$
A 3 % day flips the belief from 80 % calm to 81 % turbulent in one observation. Now predict day 2
before seeing it:
$$
p(s_2\mid y_1)=p(s_1\mid y_1)A=(0.190,0.810)\begin{pmatrix}0.95&0.05\\0.10&0.90\end{pmatrix}=(0.262,\ 0.738).
$$
That is the *predictive* regime probability — the only object a live system may condition on.

---

## 4. What the project actually implements

`src/indiafints/regimes/detector.py` — `RegimeDetector`:

```python
detector = RegimeDetector(q_low=0.333, q_high=0.667)
detector.fit(train_vix)          # stores vix_low_threshold, vix_high_threshold
labels = detector.classify(test_vix_and_drawdown)
```

- Thresholds are the $\{1/3, 2/3\}$ quantiles of **training-period India VIX**: 15.90 and 21.03.
- `turbulent` if `VIX >= 21.03` **or** trailing-20-day drawdown < −10 %.
- `calm` if `VIX < 15.90`, else `normal`.
- Fitted on train only → no threshold leakage. Good.
- `evaluate_regimes()` computes per-regime QLIKE and a Spearman rank correlation between calm and
  turbulent rankings.

**Strengths:** transparent, real-time implementable, no look-ahead, no convergence issues, two unit
tests. **Limits:** hard boundaries (a 15.89 VIX day is "calm", 15.91 is "normal"); no probability;
no transition dynamics; three *different* threshold definitions exist across the codebase (audit
F6), so "turbulent" means different things in Phases 6, 7 and `predict_live.py`.

Phase 6 result: 115 calm / 172 normal / 211 turbulent sessions in validation; $\rho=+0.385$,
$p=0.217$ between calm and turbulent rankings.

---

## 5. What an HMM would add — and what it would cost

| Gain | Cost |
|---|---|
| Soft probabilities instead of hard labels | EM convergence / local optima |
| Transition matrix → expected regime duration, a real risk statistic | new dependency (`hmmlearn`) or ~150 lines of NumPy |
| Likelihood-based model selection over $K$ | must be careful to fit on train only |
| Regime-conditional forecast distributions | **filtering vs smoothing** must be enforced in code |

**Recommended design if you build it** (this is Priority 3, not a correctness fix):

```
fit HMM(K=3) on train log-returns (2008-2019), Gaussian emissions, 10 restarts
persist params to JSON  ->  regimes/hmm_params.json
for t in validation and test:
    run ONE forward step with y_t (no re-fitting)   -> filtered p(s_t | y_{1:t})
    store argmax + probability
evaluate: QLIKE by filtered regime; DM within regime
```

The single forward step is the crucial detail: re-fitting the HMM on each rolling window is
legitimate but expensive and unstable; *not* re-fitting but using smoothed states is leakage.

---

## 6. Regime-conditioned forecasting

Once you have $p(s_t\mid y_{1:t})$, three ways to use it:

1. **Mixture of experts.** $\hat h_{t+5}=\sum_k p(s_t=k)\,\hat h^{(k)}_{t+5}$ where each expert is
   fitted on its own regime's training rows. Cheap, interpretable.
2. **Regime as a feature.** Add the filtered probability as an input to LightGBM. Simplest, and
   often as good.
3. **Regime-switching model.** Parameters switch with the state (Markov-switching GARCH; Hamilton
   1989). Most elegant, hardest to estimate, and `arch` does not support it.

Given the sample size, option 2 is the highest value-per-line-of-code and is a natural first
upgrade after fixing the correctness issues.

---

## 7. Common mistakes

- Using `.predict()` (Viterbi, smoothed) in a backtest. **Leakage.**
- Fitting the HMM on the full sample including test. **Leakage.**
- Reporting regime labels as if they were observed facts rather than model output.
- Choosing $K$ by eyeballing. Use BIC or held-out likelihood, and report the choice.
- Forgetting that a Gaussian emission on raw returns is dominated by a handful of days; fit on
  $\log r_t^2$ or use a Student-t / Gamma emission.
- Comparing regime results across phases when the definitions differ (audit F6).

---

## 8. Exercises

1. **By hand.** Reproduce §3's numbers. Then compute day 2's filtered probability for
   $y_2=-0.005$ and confirm the belief moves back toward calm.
2. **Implement the forward pass.** ~40 lines of log-space NumPy for $K=3$; validate against
   `hmmlearn` if you install it. Print the filtered probability through March 2020 — it should
   saturate near 1.0 for turbulent within a few days.
3. **Quantify the smoothing gap.** Compute filtered and smoothed states on 2020–2021 and count how
   many days they disagree. That number is the size of the leakage you would have introduced.
4. **Replace the threshold.** Persist a `RegimeDetector` to JSON and make `predict_live.py` load it
   instead of the hardcoded 15.90/21.03 constants (audit F6). Verify the labels are unchanged.
5. **Regime as a feature.** Add the filtered turbulent probability as feature 66 and rerun
   `run_ml_experiments.py`. Report the validation QLIKE delta and a DM test.

---

## 9. References

- Hamilton, J. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the
  Business Cycle. *Econometrica* 57(2), 357–384.
- Rabiner, L. (1989). A Tutorial on Hidden Markov Models and Selected Applications in Speech
  Recognition. *Proc. IEEE* 77(2), 257–286.
- Baum, L. et al. (1970). A Maximization Technique Occurring in the Statistical Analysis of
  Probabilistic Functions of Markov Chains. *Ann. Math. Stat.* 41(1).
- Ang, A. & Timmermann, A. (2012). Regime Changes and Financial Markets. *Annual Review of
  Financial Economics* 4, 313–337.
- Guidolin, M. & Timmermann, A. (2007). Asset Allocation under Multivariate Regime Switching.
  *J. Economic Dynamics and Control* 31(11).
- `hmmlearn` docs: <https://hmmlearn.readthedocs.io/>

---

## 10. Next

[13_CHANGE_POINT_DETECTION.md](13_CHANGE_POINT_DETECTION.md) — detecting the *moment* a regime
changes, which is a different problem from classifying which regime you are in.
