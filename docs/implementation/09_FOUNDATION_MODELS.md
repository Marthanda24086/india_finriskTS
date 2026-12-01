# 09 — FOUNDATION MODELS

> **Status: 📋 NOT IMPLEMENTED — nothing exists.**
>
> | Question | Answer |
> |---|---|
> | Is there a `foundation.py` / `foundation_models.py`? | **No** |
> | Any `chronos` / `timesfm` / `gluonts` / `uni2ts` dependency? | **No** |
> | Any saved foundation-model output? | **No** |
> | Any script that loads a pretrained forecaster? | **No** |
> | What does `reports/FINAL_REPORT.md` say about H4? | "CONFIRMED (Domain Realism)" — a *different* hypothesis |
>
> `docs/hypotheses.md` pre-registers **H4 = time-series foundation models** (Chronos, TimesFM,
> Moirai) with a DM-based falsification condition. The final report redefines H4 as "domain realism"
> and declares it confirmed with no experiment (audit F3). That is the single most serious integrity
> defect in the repository.

This file therefore contains (a) the exact repair for the claim, and (b) a build plan detailed enough
to execute. Theory is in [../concepts/10](../concepts/10_TIME_SERIES_FOUNDATION_MODELS.md).

---

## 1. Repairing the claim — the documentation fix (do this first)

Three edits, no code:

1. **`reports/FINAL_REPORT.md`** — replace the H4 row with:
   > **H4 (Foundation Models): NOT TESTED.** No foundation-model implementation exists in `src/`.
   > The H4 text reported here ("domain realism") is a post-hoc reformulation and must not be read as
   > the pre-registered hypothesis (see `docs/hypotheses.md`). Pre-registered H4 remains open; see
   > `docs/research/01_RESEARCH_OBJECTIVES.md`.
2. **`README.md`** — same correction in the results summary; also fix "55 tests" (68 exist).
3. **`PROGRESS.md`** — mark Phase 5.5 (Foundation Models) as *not started*.

Nothing else in the report needs to change: H1, H2, H3, H5, H6, H7 are all backed by executed code.

---

## 2. What H4 actually asked

From `docs/hypotheses.md`: pretrained time-series foundation models, applied zero-shot to the same
forecast target, should provide measurable generalisation benefit; falsified if the DM test against
the best conventional model is not significant at 5 %.

The *restated* version this documentation recommends (because it is the question a practitioner has):

> **H4′:** A zero-shot, open-weight time-series foundation model given the same information set will
> **not** beat a shallow gradient-boosted model on 5-day realised variance for NIFTY 50 at the 5 %
> level.

State the direction you would accept losing. A negative result here is a real result; a
post-hoc "confirmed" with no run is not.

---

## 3. The five modelling decisions that determine the outcome

| Decision | Options | Recommended | Why |
|---|---|---|---|
| **What does the FM forecast?** | daily $r_t$; $r_t^2$; log-RVOL directly | **daily $r_t$** | it is the quantity these models are pretrained on; variance is then derived from the predictive spread |
| **How to map to $RV_{t,t+5}$** | $\sum\hat\sigma_i^2$; $(\sum\hat\mu_i)^2$; both | $\sum_i(\hat\mu_i^2+\hat\sigma_i^2)$ | uses the whole predictive distribution, which is the point of a probabilistic forecaster |
| **Context length** | 128 / 512 / 1 024 / 8 192 | **512** | ≈2 years: long enough to span a regime, short enough to stay CPU-affordable at 1 187 origins |
| **Zero-shot or fine-tuned** | zero-shot / fine-tuned on train | **zero-shot** | fine-tuning makes it a different hypothesis and destroys the "no training" advantage |
| **Which models** | see below | Chronos-2 + TTM (both Apache-2.0, both CPU-documented) + one non-commercial (TimesFM 2.5 or Moirai 2.0) for comparison | licence-aware selection |

---

## 4. Model selection, with licences (accessed 4 Nov 2026)

| Model | Params | Context | Probabilistic | Licence | CPU documented | Use here |
|---|---|---|---|---|---|---|
| `amazon/chronos-2` | 120 M | 8 192 | 9 quantiles | Apache-2.0 | yes | **primary** |
| `ibm-granite/granite-timeseries-ttm-r2` | ~0.8 M–few M | 512/1024/1536 | point only | Apache-2.0 | yes | **cheap baseline** |
| `thuml/sundial-base-128m` | 128 M | 2 880 | generative samples | Apache-2.0 | yes | optional |
| `google/timesfm-3.0-pytorch` | 330 M | 15 360 | 9 quantiles | **non-commercial v1.0** | unverified | research-only comparison |
| `Salesforce/moirai-2.0-R-small` | 11.4 M | ~1 680 | 9 quantiles | **CC-BY-NC-4.0** | unverified | research-only comparison |

**Licence discipline (R9):** record every model's licence in `docs/sources.md` with the access date.
Do not describe a non-commercial model as deployable.

**Hardware fit:** Chronos-2 120 M FP32 ≈ 0.5 GB weights, ~1–1.5 GB peak — comfortable in 16 GB RAM
and 8 GB VRAM. TTM at <1 M parameters runs anywhere. Nothing here requires more than the RTX 5060.

---

## 5. Build plan

### 5.1 Dependencies

```bash
# primary path (Apache-2.0, CPU-friendly)
uv pip install chronos-forecasting          # pulls transformers + torch (already present)
# optional, for the cheap baseline
uv pip install granite-tsfm
# research-only comparison — only if you accept the non-commercial licence
uv pip install timesfm                      # or uni2ts for Moirai
```

Add whichever you install to `pyproject.toml` under an **optional** extras group
(`[project.optional-dependencies] foundation = [...]`), never to the core dependencies: the core
pipeline must stay runnable without a 120 M-parameter download.

### 5.2 Module layout

```
src/indiafints/models/foundation.py
    class FoundationForecaster:
        def __init__(self, model_key: str, context: int = 512, device: str = "cpu")
        def fit(self, X=None, y=None) -> "FoundationForecaster"   # no-op, zero-shot
        def predict_quantiles(self, series: np.ndarray, horizon: int = 5,
                              quantiles=(0.1,...,0.9)) -> np.ndarray   # (H, Q)
        def predict(self, X) -> np.ndarray     # variance scale, VolatilityModel contract
        def get_params(self) -> dict           # model_key, context, licence, device
```

It must implement the existing `VolatilityModel` contract (`fit`/`predict`/`get_params`, variance
scale) so it drops into `evaluate_forecasts` and `diebold_mariano_test` unchanged. That is the whole
value of having defined the ABC.

### 5.3 The mapping, in code

```python
def quantiles_to_variance(q: np.ndarray) -> np.ndarray:
    """q: (horizon, n_quantiles) of daily RETURN quantiles -> 5-day RV (scalar)."""
    taus = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    mu = q @ taus / taus.sum()                     # crude mean of the discrete dist
    var = ((q - mu[:, None])**2 * taus).sum(1) / taus.sum()
    return float(np.sum(mu**2 + var))              # E[r^2] summed over the horizon
```

Justify the choice in the report: this is $\sum_i \mathbb E[r_{t+i}^2]$ under the model's own
predictive distribution, which is the correct translation of "5-day realised variance" into a
distributional forecast.

### 5.4 Driver script

```
scripts/run_foundation_experiments.py
  --models chronos2,ttm --context 512 --device cpu --origins all
  writes reports/tables/phase9_foundation_results.md
```

For each of 1 187 test origins (or a 250-origin subsample to keep it fast), slice the last 512 daily
log returns *ending at the origin*, call `predict_quantiles(horizon=5)`, map to variance, store. Then
evaluate with the same QLIKE + DM machinery against HAR-RV, Random Forest and LightGBM.

**Cost estimate:** 1 187 forward passes at context 512. On the RTX 5060 expect ~10–20 ms each →
~15–25 s total. On CPU expect 10–30× slower → 3–10 minutes. Both are acceptable; measure, do not
guess.

---

## 6. Sanity gates before any finance result

Run these in order; each must pass before the next.

1. **Synthetic GARCH.** Generate 1 000 days from a known GARCH(1,1) with a variance jump at day 500.
   Feed the model the returns. Confirm the 90 % interval widens after the jump. If it does not, the
   plumbing (scaling, context window, quantile ordering) is wrong.
2. **Quantile monotonicity.** Assert `q[:, 0] <= q[:, 1] <= ... <= q[:, 8]` for every origin. Crossing
   quantiles indicate a modelling error, not a curiosity.
3. **Determinism.** Two calls with the same input must give identical output (these are deterministic
   forward passes, unlike Sundial's flow matching — if you use Sundial, seed it and report the
   sampling variance).
4. **Trivial benchmark.** A random-walk variance forecast ($\hat{RV}_{t,t+5}=5\hat\sigma^2_{20d}$) must
   be in the results table. If the foundation model cannot beat that, say so — that is exactly what
   the independent preprints found (arXiv:2606.27100).

---

## 7. Expected result, stated in advance

Based on the pretraining-corpus mismatch ([../concepts/10](../concepts/10_TIME_SERIES_FOUNDATION_MODELS.md)
§4) and the two 2026 preprints, the most likely outcome is:

- Chronos-2 with covariates **beats** the random walk but **does not beat** LightGBM on QLIKE;
- TTM (point-only) is clearly worse, because it gives no spread to convert into variance;
- the gap is largest in the turbulent regime, where a general-purpose prior has the least relevant
  memory.

Write that down *before* running. If the opposite happens, that is a genuinely interesting finding and
should be reported with the same care.

---

## 8. What NOT to do

- Do not download a 330 M-parameter non-commercial model "just to compare" without recording the
  licence in `docs/sources.md` (R9).
- Do not fine-tune on validation and then report validation performance.
- Do not compare a foundation model's QLIKE on non-overlapping origins against the project's
  overlapping-target QLIKE. Use the identical 1 187 origins.
- Do not claim H4 is confirmed (or falsified) from a single seed on a single asset. Report the DM
  statistic, the CI, and the caveat.

---

## 9. Exercises

1. **Sanity gate on synthetic data.** Implement §6.1. Plot the 5-day predictive interval around the
   jump. Does the width adapt with a lag of one or two days?
2. **Mapping arithmetic.** For one origin, take the 9 return quantiles, compute $\mathbb E[r^2]$ by
   hand, and compare with the code's output. Show the arithmetic in your notes.
3. **Cost measurement.** Time 20 forward passes on CPU and on the 5060 at context 512. Extrapolate to
   1 187 origins and decide the sample size you can afford.
4. **Licence audit.** Add a `Licence` column to `docs/operations/04_MODEL_REFERENCE.md` and fill it for
   every model considered. Flag non-commercial ones.
5. **Random-walk benchmark.** Compute $\hat{RV}_{t,t+5}=5\hat\sigma^2_{20d}$ on the test set and its
   QLIKE. This is the bar any foundation model must clear — quantify it before you build anything.

---

## 10. Next

[10_REGIME_DETECTION.md](10_REGIME_DETECTION.md) — what the rule-based classifier actually does.
