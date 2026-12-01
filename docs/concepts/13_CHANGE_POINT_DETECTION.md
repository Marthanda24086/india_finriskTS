# 13 — CHANGE-POINT DETECTION

> **Status in this project: 📋 NOT IMPLEMENTED.** No CUSUM, no BOCPD, no drift monitor anywhere in
> `src/` or `scripts/` (audit F20). The relevance is direct: the frozen test period 2022–2026 has a
> *lower* volatility level than 2008–2019, which is exactly why HAR-RV's VaR bands over-cover
> (H7: 1.685 % breaches at 5 % nominal). A change-point monitor is the standard tool for noticing
> that before it costs you a year of wrong intervals.

---

## 1. Regimes vs change points

| Question | Tool |
|---|---|
| "Which state am I in?" | regime classifier / HMM ([12](12_MARKET_REGIME_DETECTION.md)) |
| "When did the state change?" | change-point detection (this file) |
| "Is it changing *right now*?" | online detection / drift monitoring |
| "Did the *relationship* change?" | structural-break test on regression coefficients |

An HMM assumes switches happen with probability $A_{ij}$ and infers them jointly. Change-point
models instead assert: *there exists a set of times $\tau_1<\tau_2<\dots$ at which the data-generating
process changes, and the segments between them are homogeneous.* No transition matrix, no
stationarity *within* a regime needed beyond the segment.

---

## 2. Structural break vs change point

- **Structural break** (econometrics): a one-off, dated change in parameters — e.g. the 2008
  introduction of a new index methodology. Tested with Chow, Quandt-Andrews, Bai–Perron.
- **Change point** (statistics/ML): any abrupt change in distribution, possibly recurring.
- **Concept drift** (ML): change in $P(y\mid x)$ or $P(x)$ that degrades a trained model.

For a forecasting system, the third is the operative one: your *model* was fitted on 2008–2019 and
you want to know when it stopped describing reality.

---

## 3. CUSUM — the workhorse

### 3.1 Two-sided mean-shift CUSUM

For standardised observations $z_t=(y_t-\mu_0)/\sigma_0$:
$$
S_t^{+}=\max\big(0,\ S_{t-1}^{+}+z_t-k\big),\qquad
S_t^{-}=\max\big(0,\ S_{t-1}^{-}-z_t-k\big),
$$
alarm when $\max(S^+_t,S^-_t)>h$. Here $k$ is the **reference value** (half the shift you want to
detect, in $\sigma$ units) and $h$ the **threshold** (set by the acceptable false-alarm rate).

Classic choice: to detect a shift of size $\delta$, set $k=\delta/2$; then $h$ from the ARL
(average run length) tables — $h=4$–$5$ gives roughly an in-control ARL of 100–500 for
$\delta=1\sigma$.

### 3.2 CUSUM on *variance* — the right target here

Volatility change is a change in the second moment, so use $z_t = (r_t^2-\sigma_0^2)/\sqrt{2}\sigma_0^2$
(or work on $\log r_t^2$, which is closer to Gaussian — the log of a $\chi^2_1$ variable has known
mean $\psi(1/2)+\ln 2\approx-1.2704$ and variance $\pi^2/2\approx4.9348$).

Working on $\log r_t^2$ is the standard trick because it turns a multiplicative variance change into
an additive mean shift, which is what CUSUM is designed for.

### 3.3 Worked example

Take $\sigma_0=1\%$ daily, so $\sigma_0^2=10^{-4}$. Standardised observation
$z_t=(r_t^2-\sigma_0^2)/(\sqrt2\,\sigma_0^2)$.

A 3 % day: $r_t^2=9\times10^{-4}$; $z=(9-1)\times10^{-4}/(1.414\times10^{-4})=5.657$.
A 0.5 % day: $r_t^2=0.25\times10^{-4}$; $z=(0.25-1)/1.414=-0.530$.

With $k=0.5$, $h=5$: the 3 % day alone gives $S^+=5.657>5$ → immediate alarm. A run of five
0.5 % days accumulates $S^-=2.65$ — not yet an alarm, correctly, because low-volatility stretches
are less consequential and more common.

That asymmetry is a reason to prefer one-sided CUSUM on the upper tail for risk monitoring
(you care about variance rising, not falling).

---

## 4. Bayesian online change-point detection (BOCPD)

Adams & MacKay (2007). Maintain a distribution over the **run length** $r_t$ (time since the last
change point):

$$
p(r_t, y_{1:t}) = \underbrace{\sum_{r_{t-1}} p(r_t\mid r_{t-1})}_{\text{transition}}
\underbrace{p(y_t\mid r_{t-1},y^{(r)})}_{\text{predictive}}\underbrace{p(r_{t-1},y_{1:t-1})}_{\text{prior mass}}
$$

with the hazard function $H(r)$ giving $p(r_t=0\mid r_{t-1})=H(r_{t-1}+1)$ and
$p(r_t=r_{t-1}+1\mid r_{t-1})=1-H(r_{t-1}+1)$. A constant hazard $1/\lambda$ gives a geometric
prior on segment length with mean $\lambda$ (e.g. $\lambda=250$ days ≈ one trading year).

Output: $p(r_t=0\mid y_{1:t})$ — the probability that *today* is a change point. That is a far more
useful object than a binary alarm.

**Cost:** $O(t)$ per step naively, $O(t^2)$ overall; pruning run-length hypotheses below a mass
threshold (typically $10^{-4}$) makes it $O(t)$ in practice. At $T=4\,619$ this is milliseconds.

**Why BOCPD over CUSUM here:** it gives a probability, it handles the hazard explicitly, and its
run-length posterior is directly interpretable as "days since the current volatility regime began".

---

## 5. Offline detection

If you are allowed to look at the whole sample (for *explanatory* work, never for a backtest):

- **Binary segmentation:** find the single best split by maximising a likelihood-ratio statistic,
  recurse on both halves. $O(T\log T)$, simple, but greedy.
- **PELT** (Killick et al., 2012): exact segmentation in $O(T)$ under a linear cost, with a penalty
  $\beta$ per change point. `ruptures` implements it (`pip install ruptures`).
- **Bai–Perron:** econometric version; tests for $m$ breaks and dates them.

Applied to $\log r_t^2$ over 2008–2026, expect breaks clustering around Sep 2008, Aug 2011,
May 2013, Mar 2020, and early 2022. **Verify, do not assume** — run it and record the dates in
`docs/operations/03_DATASET_REFERENCE.md`.

---

## 6. Detection delay vs false alarms — the unavoidable trade-off

For a shift of size $\delta$ with reference $k=\delta/2$ and threshold $h$:

- Larger $h$ → longer ARL in control (fewer false alarms), longer detection delay.
- Lorden's minimax lower bound: no detector can have both small delay and small false-alarm rate;
  the best achievable delay grows like $\log(1/\alpha)/I(\delta)$ where $I$ is the KL divergence
  per observation.

**Practical guidance for daily Indian equity data:** a $\delta=1.5\times$ variance increase with
$h=5$ typically alarms within 2–5 days. That is fast enough to matter for a 5-day forecast horizon
and slow enough to ignore single-day spikes. State the choice and report the empirical ARL on
training data — that is an honest way to set $h$ without touching test.

---

## 7. How this connects to the project's actual failures

| Finding | Change-point framing |
|---|---|
| **H7 over-coverage** (1.685 % vs 5 %) | HAR-RV was fitted on a high-variance era. A CUSUM on $\log r_t^2$ crossing downward in 2022 would have flagged "variance level shifted; recalibrate" |
| **H6 split-conformal 86.2 % at 90 %** | split conformal assumes one exchangeable calibration set; a detected break invalidates it — that is *why* rolling conformal fixes it |
| **F18 coverage not guaranteed** | a change-point-aware calibration resets the score buffer at detected breaks |
| **Regime thresholds drift** (F6) | fixed VIX thresholds go stale; a break detector adapts |

This is the single most defensible research extension available: **change-point-triggered
recalibration**, tested as "does resetting the conformal buffer at a detected break improve
coverage?" That is a concrete, cheap, novel-enough experiment (Priority 3).

---

## 8. Minimal implementation sketch (proposed, ~60 lines)

```python
import numpy as np

def cusum_variance(returns: np.ndarray, k: float = 0.5, h: float = 5.0) -> np.ndarray:
    """Two-sided CUSUM on log r^2, standardised. Returns alarm flags."""
    z = np.log(np.maximum(returns**2, 1e-12))
    mu, sd = z.mean(), z.std(ddof=1)          # fit on TRAIN only
    zs = (z - mu) / sd
    sp = sn = 0.0
    alarms = np.zeros(len(returns), dtype=bool)
    for i, v in enumerate(zs):
        sp = max(0.0, sp + v - k)
        sn = max(0.0, sn - v - k)
        alarms[i] = (sp > h) or (sn > h)
    return alarms
```

Note the comment: `mu, sd` must come from training data, otherwise the detector itself leaks.

---

## 9. Exercises

1. **Hand CUSUM.** With $\sigma_0=1\%$, compute $S^+$ over the sequence of returns
   $[+2\%,-1\%,+3\%,+0.5\%,+4\%]$ at $k=0.5$. On which day does it alarm at $h=5$?
2. **Log transform.** Show algebraically that if $r_t^2=\sigma_0^2e^{\delta}$ then
   $\log r_t^2-\log\sigma_0^2=\delta$ — i.e. a variance ratio becomes an additive shift.
3. **ARL by simulation.** Simulate 10 000 in-control GARCH paths of length 500, run the CUSUM, and
   measure the mean days-to-first-alarm. Tune $h$ so the ARL exceeds 250 days. Record the value.
4. **Run it on the real data.** Apply §8 to 2008–2019 train to set $h$, then run over 2022–2026
   *without refitting*. Where does it alarm? Do those dates correspond to known events?
5. **Break-aware conformal.** Modify `RollingConformalPredictor` to clear its score buffer when a
   CUSUM alarm fires. Re-measure coverage on test. Does the 90 % level improve from 90.1 %?

---

## 10. References

- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika* 41(1/2), 100–115.
- Adams, R. P. & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection. arXiv:0710.3742.
- Killick, R., Fearnhead, P. & Eckley, I. (2012). Optimal Detection of Changepoints with a Linear
  Computational Cost (PELT). *JASA* 107(500).
- Truong, C., Oudre, L. & Vayatis, N. (2020). Selective Review of Offline Change Point Detection
  Methods. *Signal Processing* 167.
- Bai, J. & Perron, P. (1998). Estimating and Testing Linear Models with Multiple Structural
  Changes. *Econometrica* 66(1).
- Gama, J. et al. (2014). A Survey on Concept Drift Adaptation. *ACM Computing Surveys* 46(4).
- `ruptures` docs: <https://centre-borelli.github.io/ruptures-docs/>

---

## 11. Next

[14_PROBABILISTIC_FORECASTING.md](14_PROBABILISTIC_FORECASTING.md) — from a point forecast to a
distribution, and how to score one.
