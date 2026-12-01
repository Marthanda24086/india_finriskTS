# MODEL CARD TEMPLATE

Fill one card per model that produces a number you report. Based on the model-card convention
(Mitchell et al., 2019) trimmed to what this project actually has. Save as
`docs/model_cards/<model>_<target>.md`.

---

## Model details

| Field | Value |
|---|---|
| Name | |
| Version / commit | |
| Type | econometric / linear / tree ensemble / sequence NN / conformal wrapper |
| Source file | `src/indiafints/models/____.py` |
| Trained by | `scripts/____.py` |
| Target | `rv_5d` (= $\sum_{i=1}^{5} r_{t+i}^2$) |
| Output | point forecast of 5-day RV, or $\ln RVOL$ with Duan smearing |
| Loss used in fitting | OLS / MLE / MSE on log scale / other |
| Loss used in evaluation | QLIKE (primary), MSE, MAE/RMSE on annualised vol |
| Hyper-parameters | list, with whether they were searched or fixed |
| Seed | |

## Intended use

- **In scope:** ranking models on a frozen Indian index sample; producing conditional volatility
  estimates for research; input to conformal bands and VaR.
- **Out of scope:** intraday risk, single-stock risk, live trading, options pricing, any market
  where the index composition differs materially, any horizon other than 5 trading days.

## Training data

| Item | Value |
|---|---|
| Source | Yahoo Finance via `YahooProvider` (unofficial adapter) |
| Instruments | `^NSEI` target; `^NSEBANK`, `^INDIAVIX` covariates |
| Window | 2008-01-01 → 2019-12-31 |
| Rows | 2 869 |
| Features | 65 |
| SHA-256 (raw) | `8b651fb1…` — full value in `data/raw/manifest.json` |
| Known gaps | 5-row split-boundary label leak (audit F2); close-to-close RV proxy only |

## Evaluation

| Split | Window | Rows | Used for |
|---|---|---|---|
| Validation | 2020-01-01 → 2021-12-31 | 498 | model selection, reported in Phase 3–6 tables |
| Test | 2022-01-03 → 2026-10-23 | 1 187 | Phase 7 only, single read |

| Metric | Validation | Test |
|---|---|---|
| QLIKE | | |
| MSE ($\times10^{-6}$) | | |
| Vol MAE (% ann) | | |
| DM vs HAR-RV (stat, p) | | |

## Assumptions and failure modes

| Assumption | Status | Consequence if violated |
|---|---|---|
| Features known by 15:30 IST of $t$ | verified by `tests/test_no_leakage.py` | would inflate results |
| Loss is proxy-robust | QLIKE is; MSE is not | MSE rankings can flip with a better proxy |
| Stationarity of the relation | untested | 2022–2026 is a lower-vol regime; HAR over-predicts (H7) |
| Overlapping targets independent | false, $h=5$ | naive standard errors too small; DM uses NW(4) |

## Ethical and licensing notes

- Data: Yahoo Finance, unofficial; redistribution of raw data may breach their terms.
- Code: repository licence (see `LICENSE`); third-party package licences in
  [../sources.md](../sources.md).
- This card describes a **research** artefact. It is not a validated risk model.

## Changelog

| Date | Change | By |
|---|---|---|
| | | |
