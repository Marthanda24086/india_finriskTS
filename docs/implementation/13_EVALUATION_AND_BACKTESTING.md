# 13 — EVALUATION AND BACKTESTING

> **Status: ✅ Implemented and verified.** `src/indiafints/models/evaluation.py`
> (`evaluate_forecasts`, `compute_loss_series`, `diebold_mariano_test`) and
> `compute_qlike` in `src/indiafints/data/preprocessing.py`.

---

## 1. `compute_qlike`

```python
y = np.maximum(y_true, 1e-8);  h = np.maximum(y_pred, 1e-8)
return float(np.mean(np.log(h) + y / h))
```

$$
\text{QLIKE}(y,h)=\ln h+\frac{y}{h}.
$$

Patton (2011) proves this is (up to an affine transform) the **only** loss function that ranks
volatility forecasts consistently when the target is an imperfect proxy — which is exactly this
project's situation, since $RV=\sum r^2$ is a noisy proxy for latent integrated variance.

Properties, both tested:
- minimised at $h=y$: $\partial/\partial h=1/h-y/h^2=0\Rightarrow h=y$; second derivative
  $-1/h^2+2y/h^3>0$ at $h=y$;
- asymmetric: over-forecasting by 50 % costs $\ln1.5-1/1.5+1\approx0.74$, under-forecasting by 50 %
  costs $\ln0.5-2+1\approx1.31$ — **under-forecasting is penalised ~1.8× more**. That is the right
  preference for risk management.

**Note on the constant:** the mathematically equivalent form $y/h-\ln(y/h)-1$ differs from
$\ln h+y/h$ by $\ln y$, which is constant per observation and therefore does not affect comparisons.
The project uses the $\ln h+y/h$ form, so absolute values are around −6, not around 0. 1.

---

## 2. `evaluate_forecasts` — the returned dict

| Key | Definition | Scale |
|---|---|---|
| `qlike` | $\overline{\ln h+y/h}$ | variance |
| `mse_var` | $\overline{(y-h)^2}$ | variance |
| `mae_vol` | $\overline{\lvert\sqrt y-\sqrt h\rvert}$ | volatility |
| `rmse_vol` | $\sqrt{\overline{(\sqrt y-\sqrt h)^2}}$ | volatility |
| `mae_vol_annual_pct` | above $\times\sqrt{252/5}\times100$ | % annualised |
| `rmse_vol_annual_pct` | above $\times\sqrt{252/5}\times100$ | % annualised |
| `floored_count` | count of `y_pred <= 1e-8` | diagnostic |

**`floored_count` is a good diagnostic** and is under-used: any non-zero value means a forecast hit the
positivity floor, which is a modelling warning (a log-linear model extrapolating to a huge negative
value). Report it in every results table — currently it is computed and never printed.

**Annualisation check:** the factor is $\sqrt{252/5}\approx7.099$, applied to the *volatility* MAE.
Correct, since the target is a 5-day quantity. Applying it to a variance would need $252/5$.

---

## 3. `compute_loss_series` and `diebold_mariano_test`

$$
d_t=L(y_t,\hat h^A_t)-L(y_t,\hat h^B_t),\qquad
DM=\frac{\bar d}{\sqrt{\widehat{\mathrm{LRV}}(d)/T}}\ \dot\sim\ N(0,1).
$$

Implementation:

```python
q = max(h - 1, 1)                                   # Bartlett truncation lag = 4 for h=5
gamma_0 = np.var(d, ddof=0)
for j in range(1, q + 1):
    weight = 1.0 - j / (q + 1.0)                    # Bartlett kernel
    cov_j = np.mean((d[j:] - d_mean) * (d[:-j] - d_mean))
    gamma_sum += 2.0 * weight * cov_j
lr_var = gamma_0 + gamma_sum
if lr_var <= 0: lr_var = gamma_0                    # guard
dm_stat = d_mean / np.sqrt(lr_var / t_len)
p_val = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
```

**Correct:** the $h-1$ truncation for an $h$-step overlapping forecast, the Bartlett kernel, the
positive-definite fallback, and the sign convention — a **positive** statistic means model A has the
higher loss, i.e. A is worse. Every table in `reports/` uses this convention consistently (HAR is the
reference, so a positive DM means the challenger beats HAR).

**Weaknesses** (audit F9):

| Issue | Consequence |
|---|---|
| Normal approximation, no small-sample correction | with 498 observations and 12 models this is minor but should be stated |
| No lag selection rule | $q=h-1=4$ is a defensible default, not an optimum |
| No confidence interval on $\bar d$ | a p-value without a magnitude is half a result |
| No multiple-comparison control | 12 models × pairwise tests at $\alpha=0.05$ ⇒ expect false positives |
| `np.var(d, ddof=0)` uses the biased variance | negligible at $T=498$ |
| Identical forecasts return `(0.0, 1.0)` | correct, but hides the case where both models are wrong identically |

---

## 4. What the reported inference actually establishes

| Claim | Statistics | Verdict |
|---|---|---|
| H1: cross-asset helps | DM +2.646, p=0.0082 | **Established** on validation, for LightGBM, for a 65-vs-44 feature comparison that changes two things at once |
| H2: trees beat HAR | RF +3.085, p=0.0020; LGBM +2.313, p=0.0207 | **Established** |
| H3: deep ≤ trees | LSTM p=0.5789 (parity); PatchTST p=0.0108, iTransformer p=0.0281 (worse) | **Established**, with the caveat that the PatchTST implementation is not the paper's |
| H5: rankings change | Spearman ρ=0.385, p=0.217 | **Not established** — non-significance is not evidence (audit F8) |
| H6: conformal covers | empirical coverage | **Observed**, not guaranteed (audit F18) |
| H7: VaR is adequate | Kupiec/CC reject | **Rejected**, conservative direction |

**The honest summary line:** two of the seven hypotheses are cleanly established (H1, H2), one is
established with a caveat (H3), one is unestablished but plausible (H5), one is an empirical
observation rather than a test (H6), one is rejected (H7), and one was never run (H4).

---

## 5. Missing evaluation machinery

| Item | Why it matters | Priority |
|---|---|---|
| **Block bootstrap CI** for $\bar d$ | magnitude + interval, not just a p-value | **P1** |
| **Model Confidence Set** (Hansen–Lunde–Nason) | the correct tool for "which of 12 models are indistinguishable" | P3 |
| **SPA test** (Hansen 2005) | controls data-snooping across the whole model set | P3 |
| Diebold–Mariano with a small-sample $t$-approximation | better at $T=498$ | P2 |
| Pinball / CRPS / interval score | evaluates the intervals, not just the points | P2 |
| `n_evaluated` per model | hides the fabricated rows (F5, F7) | **P1** |

### 5.1 Block bootstrap, in 12 lines

```python
def block_bootstrap_ci(d, block=20, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    T = len(d); n_blocks = int(np.ceil(T / block))
    starts = np.arange(0, T - block + 1)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(starts, n_blocks, replace=True)
        sample = np.concatenate([d[i:i+block] for i in idx])[:T]
        means[b] = sample.mean()
    return np.quantile(means, [alpha/2, 1 - alpha/2])
```

Block length 20 ≈ one trading month, twice the overlap horizon. Report `(mean_diff, lo, hi)` next to
every DM p-value. That single change would raise the report's statistical credibility more than any
modelling addition.

---

## 6. Entry points

| Script | Tables produced |
|---|---|
| `run_baselines.py` | `phase3_baseline_results.md` |
| `run_ml_experiments.py` | `phase4_ml_results.md`, `phase4_h1_ablation.md` |
| `run_deep_experiments.py` | `phase5_deep_results.md` |
| `run_regime_experiments.py` | `phase6_regime_results.md` |
| `run_uncertainty_experiments.py` | `phase7_conformal_coverage.md`, `phase7_risk_backtest.md` |

All five import `evaluate_forecasts` and `diebold_mariano_test`, so a fix to either propagates
everywhere. That is the benefit of the shared evaluation module, and it is the reason to fix
`floored_count` reporting and `n_evaluated` in one place.

---

## 7. Tests

`tests/test_baselines.py` (118 lines) and `tests/test_uncertainty.py` cover: QLIKE minimised at truth,
QLIKE asymmetry, DM statistic sign and symmetry ($DM_{AB}=-DM_{BA}$), identical-forecast handling,
short-sample error, floored-count behaviour. Hand-computed Kupiec/Christoffersen values are checked.

**Not covered:** the Bartlett weights (a wrong weight vector would pass the symmetry test), the
non-positive-LRV fallback, and `n_evaluated` semantics (because it does not exist yet).

---

## 8. Exercises

1. **Asymmetry by hand.** Compute QLIKE at $h=1.5y$ and $h=0.5y$ for $y=1$; confirm the 0.74 vs 1.31
   figures in §1.
2. **DM symmetry.** Show numerically that swapping A and B negates the statistic and leaves $p$
   unchanged. Then break the Bartlett weight on purpose and confirm the test still passes — proving the
   test suite has a gap.
3. **Bootstrap.** Implement §5.1 for RF vs HAR and report the CI. Is zero inside it? Does the DM
   p-value agree?
4. **Floored count.** Print `floored_count` for all five model families. Any non-zero value is a bug
   worth chasing.
5. **MCS.** Implement the Model Confidence Set (or use `arch.bootstrap.MCS`) over the 12 models on
   validation and report the survivor set. Does LightGBM survive alongside HAR?

---

## 9. Next

[14_DASHBOARD.md](14_DASHBOARD.md) — and why it currently cannot start.
