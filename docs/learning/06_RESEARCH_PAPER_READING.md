# 06 — RESEARCH PAPER READING

How to read a forecasting paper in this field without being fooled, and a sequenced list tied to
the phases of this project. Verified citations and links live in
[../research/03_LITERATURE_REVIEW.md](../research/03_LITERATURE_REVIEW.md); this file is about
*method*, not bibliography.

Rule **R2**: if you cannot verify a paper's venue, year or arXiv ID, mark it **UNVERIFIED**. Never
copy a citation from a blog post.

---

## 1. The three-pass method (adapted)

| Pass | Time | Read | Output |
|---|---|---|---|
| 1 | 5 min | title, abstract, figures, conclusion | is this relevant at all? |
| 2 | 45 min | intro, method, results tables | can I state their claim in one sentence? |
| 3 | 3 h | full, with the appendix | could I reimplement it? what did they not report? |

Most papers die in pass 1. That is a feature: 80 % of the time you should be reading the 20 % that
matters for your question.

---

## 2. The seven questions to ask every forecasting paper

1. **What is the target, exactly?** Latent variance, realised variance, squared return, absolute
   return? Papers often switch between them without saying so, and the loss's robustness depends
   on it.
2. **What is the horizon, and do targets overlap?** Overlap invalidates naive standard errors.
   Check whether they say "Newey–West" or "HAC" anywhere.
3. **What is the loss?** MSE/Q MSE/QLIKE. If it is MSE on a noisy proxy, rankings can flip under a
   better proxy (Patton 2011). This is the single most common weakness in DL-for-volatility papers.
4. **How many observations?** 2 869 here. A paper with 2.9 k rows claiming a 3 % gain from a
   100 k-parameter Transformer is reporting noise unless it has an interval estimate.
5. **What is the split?** Chronological and frozen, or random? Random splits on time series are
   invalid, and they still appear.
6. **Was the test set used more than once?** Look for "we tuned on the test set" in the appendix,
   or hyper-parameters apparently chosen with knowledge of test results.
7. **Is the baseline strong?** HAR-RV and a well-tuned LightGBM. If the baseline is AR(1), the
   improvement is meaningless.

---

## 3. Red flags

| Red flag | Why it matters |
|---|---|
| "Statistically significant improvement" with no test named | no test was run |
| p < 0.05 with 40 comparisons | expect 2 false positives by chance (F9) |
| RMSE on variance | dominated by a few high-vol days |
| "Our model captures volatility clustering" | every volatility model does |
| Transformer beats HAR by 2 % at n = 500 | noise |
| Diebold–Mariano with no HAC lag | overlapping losses |
| Code "available on request" | unverifiable |
| Non-stationary target, no differencing discussion | spurious fit |

---

## 4. Sequenced reading list (mapped to this project)

### Core (read these properly)

| Order | Paper | Read for | Phase |
|---|---|---|---|
| 1 | Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*, J. Econometrics 160(1) | **why QLIKE**. Read twice: once for the theorem, once for the ranking-flip example | 3 |
| 2 | Corsi (2009), *A simple approximate long-memory model of realized volatility*, J. Financial Econometrics | HAR; the day/week/month cascade | 3 |
| 3 | Bollerslev (1986), GARCH | persistence, multi-step recursion | 3 |
| 4 | Nelson (1991), EGARCH | asymmetry, why log-variance | 3 |
| 5 | Glosten, Jagannathan & Runkle (1993), GJR | leverage term | 3 |
| 6 | Diebold & Mariano (1995) | the pairwise test used everywhere here | 4 |
| 7 | Kupiec (1995); Christoffersen (1998) | VaR backtests, the two used here | 7 |
| 8 | Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018), conformal | finite-sample coverage | 7 |
| 9 | Angelopoulos & Bates (2023), gentle introduction to conformal | implementation detail `⌈(n+1)(1−α)⌉/n` | 7 |
| 10 | Acerbi & Szekely (2014), backtesting ES | the test this repo does **not** run (F17) | 7 |

### Model-family papers

| Paper | Use | Reality check |
|---|---|---|
| Hochreiter & Schmidhuber (1997) | LSTM gates | implemented faithfully here |
| Vaswani et al. (2017) | attention | |
| Zeng, Chen, Zhang & Xu (2023), *Are Transformers effective for time series forecasting?* | the sceptical baseline (linear models win) | the most useful paper for interpreting H3 |
| Nie, Nguyen, Sinthong & Kalagnanam (2023), iTransformer | variates as tokens | repo omits instance normalisation (F16) |
| Bai, Kolter & Koltun (2018), TCN | convolutional alternative | not implemented; good Week-5 contrast |

### Foundation models (H4 — not implemented here)

| Model | Reference | Note |
|---|---|---|
| Chronos / Chronos-2 | arXiv:2510.15821 | version and licence must be checked before use |
| TimesFM | arXiv:2310.10688 (v1) | |
| Moirai | — | verify before citing |
| GIFT-Eval | arXiv:2410.10393 | benchmark for zero-shot forecasting |

Treat all four as **UNVERIFIED until you open the paper**. The audit found the project's own docs
disagree about H4 (F3), which is exactly what happens when a claim is copied instead of checked.

### Regimes and change points

| Paper | Use |
|---|---|
| Hamilton (1989) | Markov-switching; filtered vs smoothed states |
| Adams & MacKay (2007) | Bayesian online change-point detection |

Neither is implemented (U20, U21). The repo uses quantile rules instead, which is a defensible
cheap proxy — but it is not a latent-state model, and the write-up should not imply otherwise.

### Methodology / meta-research

| Paper | Use |
|---|---|
| López de Prado (2018), *Advances in Financial Machine Learning*, ch. 7 | purging and embargo — the fix for F2 |
| Bailey, Borwein, López de Prado & Zhu (2014), *Pseudo-mathematics and financial charlatanism* | backtest overfitting; why 7 hypotheses need correction |
| Harvey, Liu & Zhu (2016), *…and the cross-section of expected returns* | multiple-testing thresholds in finance |

---

## 5. How to read a results table in this field

Before you believe a number:

```
1. Count the rows.          n = 498?  Then a 0.02 QLIKE difference is small.
2. Find the baseline.       Is HAR-RV in the table? If not, ask why.
3. Find the loss.           QLIKE or MSE? If MSE on variance, discount.
4. Find the test.           DM stat, HAC lag, p-value. If absent, no claim.
5. Find the interval.       Almost never present. That is your opportunity.
6. Find the split dates.    Overlap with your own test set? Then it is not out-of-sample.
7. Find the seed count.     One seed for a neural net is an anecdote.
```

---

## 6. Note-taking discipline

Use [../templates/PAPER_READING_TEMPLATE.md](../templates/PAPER_READING_TEMPLATE.md). The section
that earns its keep is **"Assumptions that must hold — and do they hold for Indian daily index
data?"** Most papers fail there, not in the algebra.

Keep one line per paper in a running file:

```
Corsi 2009 — HAR. Assumes RV from intraday. Here: close-to-close proxy. Scale warning F15.
Patton 2011 — QLIKE robust to proxy noise. MSE is not. Explains phase 3 ranking.
Zeng 2023 — linear beats Transformer on long horizons. Consistent with H3 at n=2.9k.
```

## 7. Minimum reading to defend this project

If you read only four: **Patton (2011), Corsi (2009), Zeng et al. (2023), Lei et al. (2018).** Those
four cover the loss, the baseline, the deep-learning verdict and the intervals — i.e. every claim
the project makes.

## Next

[07_PRACTICAL_EXERCISES.md](07_PRACTICAL_EXERCISES.md) — exercises at three levels of difficulty.
