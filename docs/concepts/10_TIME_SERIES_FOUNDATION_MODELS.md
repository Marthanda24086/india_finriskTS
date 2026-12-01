# 10 — TIME-SERIES FOUNDATION MODELS

> **Status in this project: 📋 NOT IMPLEMENTED.** There is no `foundation.py`, no wrapper, no
> dependency, no saved output. H4 was pre-registered as a foundation-model hypothesis and then
> silently redefined as "domain realism" in the final report — see
> [../00_PROJECT_AUDIT.md](../00_PROJECT_AUDIT.md) F3. This file is therefore **theory plus a
> build plan**, and every claim about a model's capability is sourced from that model's own
> documentation, with the access date recorded.

---

## 1. What a foundation model is, in one paragraph

Take the LLM recipe — pretrain one large model on a very broad corpus, then apply it to new tasks
with little or no task-specific training — and apply it to time series. Instead of fitting a
model per series, you load a network that has already seen hundreds of millions of series and
ask it to forecast yours from the raw numbers, in one forward pass. No gradient step required.

The appeal for a small-data problem is obvious: 2 869 training days is not much. The risk is
equally obvious: those pretraining corpora are dominated by energy load, traffic, weather and
retail demand — series that are strongly seasonal, low-noise and *stationary in level after
differencing*. Daily equity returns are none of those things.

---

## 2. The four moving parts

| Concept | Meaning | Why it matters here |
|---|---|---|
| **Pretraining corpus** | the data the model saw | determines the inductive bias; Monash/GIFT-Eval style corpora under-represent financial returns |
| **Tokenisation** | how a series becomes tokens — usually **patching** (fixed-length sub-sequences projected to a vector) | patches are why these models can take long context cheaply |
| **Objective** | usually next-patch prediction with **quantile (pinball) loss**, or a generative flow | quantile loss is why they emit intervals for free |
| **Adaptation** | zero-shot, few-shot, or fine-tuning | zero-shot is the honest baseline; fine-tuning partially destroys the "no training" advantage |

**Self-supervised forecasting objective** (Chronos-style): scale the series, patch it, mask the
future patches, and train the model to predict the *distribution* of each future patch value.
With quantile heads the loss is the pinball loss
$$
\rho_\tau(y,\hat q)=\max\big(\tau(y-\hat q),\,(\tau-1)(y-\hat q)\big),
$$
summed over quantile levels $\tau\in\{0.1,\dots,0.9\}$.

---

## 3. The models, as documented (accessed 4 November 2026)

Everything in this table was read from the models' own model cards / papers / repositories. Items
I could not confirm are marked **UNVERIFIED** rather than guessed.

| Model | Version | Params | Max context | Multivariate | Probabilistic | Licence | CPU documented |
|---|---|---|---|---|---|---|---|
| **Chronos-2** | `amazon/chronos-2` (Oct 2025) | 120 M (also 28 M "small") | 8 192 (horizon 1 024) | **Yes** + covariates | 9 quantiles | Apache-2.0 | **Yes** |
| **TimesFM** | 3.0 (Aug 2026) | 330 M | 15 360 | **Yes** (new in 3.0) | 9 quantiles | **Non-commercial v1.0** | UNVERIFIED |
| **TimesFM** | 2.5 (Sep 2025) | 200 M (+30 M quantile head) | 16 k | No | quantiles | Apache-2.0 | not documented |
| **Moirai** | 2.0-R-small (2025) | **11.4 M** | ~1 680 in examples | **No** (independent univariate) | quantiles | **CC-BY-NC-4.0** | UNVERIFIED |
| **Granite TTM** | r2 / r2.1 | ~0.8 M–few M | 512/1024/1536 fixed | Yes (channel-independent) | **point only** | Apache-2.0 | **Yes** |
| **Sundial** | `thuml/sundial-base-128m` (2025) | 128 M | 2 880 | No | **generative samples** | Apache-2.0 | **Yes** (M1 Pro benchmarked) |
| Lag-Llama | Feb 2024 | UNVERIFIED | trained at 32 | No | distribution | UNVERIFIED | UNVERIFIED |

Sources: `huggingface.co/amazon/chronos-2`, arXiv:2510.15821;
`github.com/google-research/timesfm`, `huggingface.co/google/timesfm-3.0-pytorch`;
arXiv:2511.11698, `huggingface.co/Salesforce/moirai-2.0-R-small`;
`huggingface.co/ibm-granite/granite-timeseries-ttm-r2`, arXiv:2401.03955;
`huggingface.co/thuml/sundial-base-128m`, arXiv:2502.00816.

### 3.1 Version discipline — read this before citing anything

The most common error in student write-ups is citing "Chronos" when Chronos-2 exists, or
"TimesFM 2.0" when 3.0 shipped. Capabilities changed **qualitatively** between versions:

- Chronos 1.0 was **univariate, sample-based**; Chronos-2 is multivariate with covariates, quantile
  output, and 8 192 context.
- TimesFM was univariate through 2.5; **3.0 is native multivariate**.
- Moirai 1.x was multivariate with a mixture distribution head; **Moirai 2.0 is explicitly
  univariate** and quantile-based — a deliberate *reduction* in scope to a 11.4 M model.

So "foundation models handle multivariate covariates" is true for Chronos-2 and TimesFM 3.0 and
false for Moirai 2.0. Always name the version.

### 3.2 Licences are a real constraint (Rule R9)

- TimesFM 3.0 weights: **non-commercial v1.0**; commercial use only through Google Cloud. Weights
  up to 2.5 remain Apache-2.0.
- Moirai 2.0: **CC-BY-NC-4.0**, "research purposes only".
- Chronos-2, TTM, Sundial: Apache-2.0.

For a portfolio project, non-commercial research use is fine — but the moment you quantify
"deployable", the licence is part of the answer. Record it in `docs/sources.md`.

---

## 4. Why general-purpose pretraining may fail on Indian equity volatility

Six concrete mechanisms, each testable:

1. **Distribution shift.** Pretraining corpora are dominated by positive, bounded, seasonal series
   (electricity demand, web traffic). Daily log returns are mean-zero, unbounded, heavy-tailed.
   The model's implicit prior — "tomorrow looks like a smoothed version of today" — is wrong here.
2. **The target is a variance, not a level.** The quantity we want is $RV_{t,t+5}=\sum r^2$, which
   is *invisible* in a single return series. A univariate forecaster of $r_t$ learns nothing about
   $r^2$ clustering unless the loss happens to reward it.
3. **No cross-asset information.** VIX and Bank NIFTY are where most of the H1 signal lives.
   A univariate model cannot see them; a covariate-aware one (Chronos-2, TimesFM 3.0) can, but only
   if the covariate plumbing is used correctly.
4. **Scale ambiguity.** Returns are ~$10^{-2}$; the models' instance normalisation is designed for
   series with meaningful scale. Mapping returns to variance amplifies this.
5. **Regime breaks.** Pretraining assumes the future resembles the past within a series; 2020 and
   2022 are structural breaks.
6. **Overlapping labels.** Our 5-day targets overlap by 4 days. Foundation models are usually
   evaluated on non-overlapping holdouts (GIFT-Eval), so their reported accuracy is not comparable
   to our QLIKE on overlapping windows.

**Independent evidence (third-party preprints, not vendor claims):** arXiv:2606.27100 benchmarks
TimeGPT, TimesFM-2.5, Moirai-2.0, Chronos and Chronos-2 against a random walk on five US equities
and finds foundation models lead the ranking *but* beat the random walk only marginally, with
Diebold–Mariano significance in just 2 of 10 task-level comparisons. arXiv:2610.25822 reports that
on simulated processes and 56 assets, shortening context 256→64 raises MAE for every model and
that **no configuration beats forecasting zero**. Both are preprints; treat them as motivation, not
proof. Together they say: *foundation models are priors, not oracles.*

---

## 5. What a credible implementation would look like here

This is the plan that would make H4 testable. It does not exist yet.

```
scripts/run_foundation_experiments.py          # new
  ├─ load train/val features (existing parquet)
  ├─ build per-origin input series:
  │     target  = daily log return r_t          (what the FM forecasts)
  │     covars  = india_vix_close, banknifty_return_1d, nifty_drawdown_20d
  ├─ for each model in {chronos-2, timesfm-2.5, ttm-r2, sundial-128m}:
  │     ├─ context = last 512 days ending at origin t
  │     ├─ quantiles at τ = 0.1..0.9 for horizon 5
  │     └─ map to variance:  mean(r̂)² + Var(r̂)  per day, sum over 5 days
  ├─ evaluate with the SAME evaluate_forecasts() + QLIKE + DM vs HAR-RV
  └─ write reports/tables/phase9_foundation_results.md
```

Design decisions that must be made explicitly, because they determine the result:

| Decision | Options | Recommendation |
|---|---|---|
| What does the FM forecast? | daily $r_t$; daily $r_t^2$; log-RVOL directly | forecast $r_t$ and derive variance from the predictive **spread** — that is the honest use of a probabilistic forecaster |
| Mapping to $RV_{t,t+5}$ | $\sum_i \hat\sigma_i^2$; $\big(\sum_i \hat\mu_i\big)^2$; combination | use $\sum_i(\hat\mu_i^2+\hat\sigma_i^2)$ and document it |
| Context length | 512 / 1 024 / 8 192 | 512 (2 years) — matches our regime scale and stays cheap on CPU |
| Zero-shot vs fine-tuned | zero-shot only / fine-tune on train | **zero-shot first**; a fine-tuned FM is a different hypothesis |
| Device | CPU for TTM/Moirai (small), GPU for Chronos-2 | measure both; 16 GB RAM is ample at these sizes |

**Hardware reality:** Chronos-2 120 M in FP32 is ~0.5 GB of weights, ~1 GB peak — comfortable. A
512-day context × 1 187 origins is 1 187 forward passes; at ~10 ms per pass on the RTX 5060 that
is ~12 s. On CPU, expect 10–30× slower but still minutes, not hours. This is the one part of the
project where the GPU genuinely changes feasibility.

---

## 6. Honest expectations

Write the hypothesis with a direction you would accept being wrong about. Based on §4:

- **H4-restated:** *A zero-shot general-purpose time-series foundation model, given the same
  information set, will not beat a shallow gradient-boosted model on 5-day realised variance for
  NIFTY 50 at the 5 % level.*
- **Why this is the interesting form:** it is falsifiable, it is cheap to run, and it is the
  question a practitioner actually has. If Chronos-2 *does* win, that is a genuinely publishable
  small result for an Indian-market paper.
- **What would make it win:** covariates switched on, context ≥ 512, and the variance derived from
  the predictive spread rather than the point forecast.

---

## 7. Exercises

1. **Read three model cards.** For Chronos-2, TimesFM 3.0 and Moirai 2.0, extract: parameter count,
   context limit, licence, quantile levels, and whether covariates are supported. Put them in
   `docs/templates/MODEL_CARD_TEMPLATE.md` format.
2. **Sanity-check a forecaster.** Before any finance work, run Chronos-2 on a synthetic
   GARCH(1,1) path with known parameters. Does the predictive interval widen after a shock? If not,
   the plumbing is wrong, not the model.
3. **Compute the mapping.** For a single origin, take 9 return quantiles, reconstruct a discrete
   distribution, compute $\mathbb E[r^2]$, and compare with $RV_{t,t+5}$. Show the arithmetic.
4. **Cost it.** Time one forward pass on CPU and on the RTX 5060 at context 512. Extrapolate to
   1 187 origins. Decide whether the experiment fits in your evening.
5. **Licence audit.** Add a `Licence` column to `docs/operations/04_MODEL_REFERENCE.md` and fill it
   for every model you would consider. Flag anything non-commercial.

---

## 8. References (all opened 4 Nov 2026)

- Ansari, A. F. et al. (2024). Chronos: Learning the Language of Time Series. TMLR.
  arXiv:2403.07815.
- Amazon Science (2025). *Chronos-2: from univariate to universal forecasting.* arXiv:2510.15821;
  blog `amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting`.
- Das, A. et al. (2024). A Decoder-only Foundation Model for Time-series Forecasting (TimesFM).
  ICML. arXiv:2310.10688. *(Note: no arXiv ID for TimesFM 3.0 was confirmed; the repository still
  cites 2310.10688.)*
- Google Research blog (31 Aug 2026). *TimesFM 3: a zero-shot foundation model for multivariate
  forecasting.*
- Woo, G. et al. (2024). Unified Training of Universal Time Series Forecasting Transformers
  (Moirai). ICML. arXiv:2402.02592.
- Salesforce (2025). Moirai 2.0. arXiv:2511.11698.
- Ekambaram, V. et al. (2024). Tiny Time Mixers (TTM). NeurIPS. arXiv:2401.03955.
- Liu, Y. et al. (2025). Sundial: A Family of Highly Capable Time Series Foundation Models.
  ICML. arXiv:2502.00816.
- Rasul, K. et al. (2023). Lag-Llama. arXiv:2310.08278.
- Aksu, T. et al. (2024). GIFT-Eval: A Benchmark for General Time Series Forecasting Model
  Evaluation. arXiv:2410.10393.
- *Pretrained Time-Series Foundation Models for Financial Return Forecasting.* arXiv:2606.27100
  (preprint, Jun 2026).
- *Conflicting History in Foundation Model Return Forecasts.* arXiv:2610.25822 (preprint, Oct 2026).

---

## 9. Next

[11_BAYESIAN_MODELLING.md](11_BAYESIAN_MODELLING.md) — priors, posteriors, and why the HMM in
[12](12_MARKET_REGIME_DETECTION.md) is a Bayesian object.
