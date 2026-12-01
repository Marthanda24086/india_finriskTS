# 07 — STATISTICAL INFERENCE

What the project's tests can establish, what they cannot, and what to add. The current implementation is
correct as far as it goes (DM with Newey–West, Kupiec, Christoffersen); the gaps are multiplicity control,
effect sizes with intervals, and a test of H5 that is actually a test.

---

## 1. The Diebold–Mariano test, precisely

Loss differential $d_t=L(y_t,\hat h^A_t)-L(y_t,\hat h^B_t)$. Then
$$
DM=\frac{\bar d}{\sqrt{\widehat{\mathrm{LRV}}(d)/T}},\qquad
\widehat{\mathrm{LRV}}=\hat\gamma_0+2\sum_{j=1}^{q}\left(1-\frac{j}{q+1}\right)\hat\gamma_j,
$$
with $\hat\gamma_j=\frac1T\sum_t (d_t-\bar d)(d_{t-j}-\bar d)$ and $q=h-1$ for an $h$-step overlapping
forecast.

| Property | Status in `models/evaluation.py` |
|---|---|
| Bartlett kernel | ✅ |
| $q=h-1=4$ | ✅ |
| Positive-definiteness fallback | ✅ (`lr_var <= 0 → gamma_0`) |
| Sign convention (positive ⇒ A worse) | ✅, applied consistently |
| Two-sided p via normal approximation | ✅ |
| Small-sample correction (Harvey–Leybourne–Newbold) | ❌ |
| Lag selection rule | ❌ (fixed at $h-1$) |
| Effect size / CI | ❌ |

### 1.1 Why $q=h-1$ is right

With an $h$-step forecast, $d_t$ and $d_{t-h}$ share all $h$ target returns; $d_t$ and $d_{t-h-1}$ share
none. So the autocorrelation of $d$ is non-zero up to lag $h-1$ and zero beyond. Truncating at $h-1$ is
the theoretically motivated choice, not a heuristic.

### 1.2 The small-sample correction

Harvey, Leybourne & Newbold (1997) replace the normal critical value with a $t_{T-1}$ one and multiply
the statistic by $\sqrt{(T+1-2h+h(h-1)/T)/T}$. At $T=498$, $h=5$ the adjustment is ≈1.004 — negligible
here, but state it rather than leaving it implicit.

---

## 2. The multiplicity problem — quantified

Twelve models ⇒ $\binom{12}{2}=66$ pairwise comparisons. At α=0.05 with all models equally good, the
expected number of false positives is $66\times0.05=3.3$. The project reports only a handful of DM tests
(against HAR and against LightGBM), so the realised exposure is lower — but "we tested 7 hypotheses and
reported the ones that came out" is the same problem in a different guise.

### 2.1 Three defensible responses

| Approach | Rule | Effect on the project's results |
|---|---|---|
| **Bonferroni** | α/12 = 0.0042 | RF vs HAR (p=0.0020) **survives**; LightGBM (p=0.0207) does not |
| **Holm–Bonferroni** | step-down, ordered p | same conclusion, slightly more power |
| **Model Confidence Set** | report the survivor set | likely: {RF, LGBM, LSTM} survive; HAR excluded |

The cheapest honest action is to *state* the Bonferroni threshold in the results section and note which
findings survive. One sentence; large credibility gain.

---

## 3. Effect sizes with intervals (the missing half of every result)

A p-value tells you the sign is resolvable; it does not tell you how big the difference is.

```python
def block_bootstrap_ci(d, block=20, n_boot=2000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    T, nb = len(d), int(np.ceil(len(d)/block))
    starts = np.arange(T - block + 1)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(starts, nb, replace=True)
        means[b] = np.concatenate([d[i:i+block] for i in idx])[:T].mean()
    return means.mean(), *np.quantile(means, [alpha/2, 1-alpha/2])
```

Block length 20 ≈ one trading month ≈ 4× the overlap horizon, which is enough to capture the dependence
induced by overlapping targets.

**Report as:** `ΔQLIKE = 0.079 [0.021, 0.137], DM p = 0.008`. That is a result a reader can act on.

---

## 4. Overlapping forecasts — where the project's inference is weakest

The 5-day target at daily origins means:
- consecutive $RV$ values share 4 of 5 returns;
- consecutive *errors* are therefore correlated;
- consecutive *breach indicators* in the VaR backtest are correlated.

**Handled correctly:** the DM test's Bartlett kernel at $q=4$.

**Handled incorrectly:**
1. **Christoffersen's independence test is invalid here.** It assumes $I_t$ is a first-order Markov chain
   under the null of independence; with overlapping 5-day windows, $I_t$ is autocorrelated by
   construction, so the test rejects a correct model. Fix: subsample every 5th day.
2. **Conformal effective sample size.** A 252-day score buffer of overlapping-target scores contains
   roughly $252/5\approx50$ independent observations, so the $\pm1/(n+1)$ term is ~2 pp, not 0.4 pp.
3. **Per-regime samples.** 115 calm days with 5-day overlap ≈ 23 independent observations. Any
   per-regime QLIKE comparison is therefore very noisy — which is the real reason H5 is not established,
   more than the statistic chosen.

---

## 5. Testing H5 properly

Current: Spearman ρ between calm and turbulent rankings, "supported if ρ < 0.90" (audit F8).

### 5.1 Why it fails

With 12 models, ρ has a standard error around $1/\sqrt{11}\approx0.30$. An estimate of 0.385 with
p=0.217 is compatible with "no relationship" **and** with "moderate relationship". A non-significant test
cannot support a hypothesis of difference.

### 5.2 A design that works

**Statistic:** the number of **rank inversions** between the calm and turbulent orderings. Observed value
$I_{obs}$.

**Null:** regime labels carry no information about which model is better. Construct the null by
**permuting the regime labels** within the validation window (preserving each regime's sample size),
recomputing per-regime QLIKE and the inversion count, 1 000 times.

**Decision:** $p=\frac{1}{1000}\sum_b \mathbb 1\{I_b\ge I_{obs}\}$.

**Why this works:** it tests the actual claim ("the ordering differs more than chance would produce"),
it uses the same statistic the claim is about, and it accounts for the small per-regime samples because
the null is generated with the same sizes.

Complementary evidence: a per-regime DM test (calm-#1 vs turbulent-#1) with a block bootstrap CI.

---

## 6. Confidence intervals for coverage

An empirical coverage of 90.1 % on 1 187 days has a binomial standard error of
$$
\sqrt{0.901\times0.099/1187}=0.87\ \text{pp}.
$$
But with 5-day overlap the effective $n$ is ≈237, giving an SE of ≈1.9 pp. So:

- 90.1 % ± 1.9 pp contains 90 % comfortably → "consistent with nominal".
- 86.2 % ± 2.6 pp does *not* contain 90 % → "genuinely under-covers".

Report these intervals. It converts a bare number into a finding.

---

## 7. VaR backtests

Both implemented tests are algebraically correct. The inference issues:

| Issue | Consequence | Fix |
|---|---|---|
| Overlapping origins | $LR_{IND}$ rejects regardless | subsample every 5th day |
| Two-sided POF | a rejection can mean conservative *or* dangerous | always report the empirical rate |
| No ES test | H7's stated condition untested | Acerbi–Szekely $Z_1$ |
| No power analysis | with 4 breaches at 99 %, the test has little power either way | state it |

A useful sanity statement: with 1 187 observations and a true 1 % rate, the 95 % confidence interval for
the breach count is roughly 3–11. Observing 4 is at the low edge but not extreme; the rejection comes
mostly from the *joint* test and the independence term.

---

## 8. Practical significance vs statistical significance

| Finding | Statistical | Practical |
|---|---|---|
| RF beats HAR by 0.0995 QLIKE | p=0.0020 ✅ | a 90 % interval spans an order of magnitude; 0.1 QLIKE is a ~10 % loss reduction — modest |
| LSTM parity with LightGBM | p=0.579 | equivalent in practice |
| Rolling conformal 90.1 % vs split 86.2 % | descriptive | 3.9 pp of coverage on 1 187 days ≈ 46 more days covered — **material** |
| 8 threads vs 16 | measured | 40 % wall-clock — **material** |

The pattern: the *engineering* findings are large, the *forecasting* findings are small. Say so. A
project that honestly reports "we improved QLIKE by 1.6 %" is more credible than one that reports "we
significantly outperformed the baseline" without a magnitude.

---

## 9. What to add, in order

| Addition | Lines | Value |
|---|---|---|
| Block bootstrap CI next to every DM p-value | ~15 | **highest** |
| Coverage CIs (binomial, overlap-adjusted) | ~10 | high |
| Bonferroni note in the results section | 1 sentence | high |
| Permutation test for H5 | ~40 | high |
| Non-overlapping VaR backtest | ~15 | high |
| MCS over the 12 models | ~30 (or use `arch.bootstrap.MCS`) | medium |
| HLN small-sample DM correction | ~5 | low (negligible at T=498) |
| SPA test | ~40 | medium |

---

## 10. Exercises

1. **Compute a CI.** For RF vs HAR, run §3's bootstrap and report `ΔQLIKE [lo, hi]` alongside the DM
   p-value. Is zero excluded?
2. **Coverage CI.** Compute the overlap-adjusted CI for 86.2 % and 90.1 %. Which is compatible with 90 %?
3. **Permutation H5.** Implement §5.2 and report the permutation p-value. Does H5 survive?
4. **Bonferroni.** List all DM p-values reported in the project; apply Holm–Bonferroni; state which
   findings survive.
5. **Power.** Simulate two identical models 1 000 times at $T=498$ with $h=5$ overlap; how often does DM
   reject at α=0.05? That is your empirical size — it should be ≈5 %.

---

## 11. References

- Diebold, F. & Mariano, R. (1995). Comparing Predictive Accuracy. *JBES* 13(3), 253–263.
- Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the Equality of Prediction Mean Squared Errors.
  *International Journal of Forecasting* 13(2), 281–291.
- Newey, W. & West, K. (1987). *Econometrica* 55(3), 703–708.
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica* 68(5), 1097–1126.
- Hansen, P. R. (2005). A Test for Superior Predictive Ability. *JBES* 23(4), 365–380.
- Hansen, P. R., Lunde, A. & Nason, J. (2011). The Model Confidence Set. *Econometrica* 79(2), 453–497.
- Romano, J. & Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data Snooping.
  *Econometrica* 73(4), 1237–1282.
- Kupiec, P. (1995). *Journal of Derivatives* 3(2).
- Christoffersen, P. (1998). *International Economic Review* 39(4), 841–862.
- Acerbi, C. & Szekely, B. (2014). Backtesting Expected Shortfall. *Risk* (Dec).
- Politis, D. & Romano, J. (1994). The Stationary Bootstrap. *JASA* 89(428), 1303–1313.
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

---

## 12. Next

[08_RESEARCH_LIMITATIONS.md](08_RESEARCH_LIMITATIONS.md) — the full, honest list.
