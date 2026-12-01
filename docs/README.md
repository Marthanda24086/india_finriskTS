# IndiaFinTS-Risk — Documentation Index

This directory is the full documentation system for **IndiaFinTS-Risk**: a reproducible
research framework for 5-day realised-volatility forecasting and distribution-free risk
quantification on Indian equity indices (NIFTY 50, NIFTY Bank, India VIX).

Everything here was written **after inspecting the actual repository** on branch
`opt/hardware-acceleration` (commit `072be10`). Where the code does something different
from what a paper or an earlier report claims, this documentation says so.

Legend used throughout:

| Label | Meaning |
|---|---|
| ✅ **Implemented & verified** | Code exists and was executed or read end-to-end; behaviour confirmed |
| ⚠️ **Implemented, not verified** | Code exists but was not executed during documentation, or depends on environment |
| 🟡 **Partial** | Implemented with acknowledged gaps or deviations |
| ❌ **Broken** | Code exists but fails at runtime |
| 📋 **Planned** | Not implemented; described as a target only |

---

## Read in this order

1. **[00_PROJECT_AUDIT.md](00_PROJECT_AUDIT.md)** — what actually exists, what is broken, what is
   missing. Start here if you want the truth about the codebase.
2. **[01_START_HERE.md](01_START_HERE.md)** — orientation, first-day checklist, next milestone.
3. **[02_PROJECT_OVERVIEW.md](02_PROJECT_OVERVIEW.md)** — research question and design.
4. **[03_SYSTEM_ARCHITECTURE.md](03_SYSTEM_ARCHITECTURE.md)** — data flow through real modules.
5. **[04_REPOSITORY_STRUCTURE.md](04_REPOSITORY_STRUCTURE.md)** — where to edit what.
6. **[05_INSTALLATION_AND_ENVIRONMENT.md](05_INSTALLATION_AND_ENVIRONMENT.md)** — verified setup.
7. **[06_EXECUTION_GUIDE.md](06_EXECUTION_GUIDE.md)** — every runnable pipeline, in order.

Then pick a track:

- **Learning the maths** → `concepts/`
- **Understanding the code** → `implementation/`
- **Using your laptop properly** → `hardware/`
- **Doing research** → `research/`
- **Studying** → `learning/`
- **Running things** → `operations/`
- **Writing things up** → `templates/`

---

## Core documents

| File | Purpose | Status of what it documents |
|---|---|---|
| [00_PROJECT_AUDIT.md](00_PROJECT_AUDIT.md) | Functionality inventory, defects F1–F20, leakage review | — |
| [01_START_HERE.md](01_START_HERE.md) | Orientation + first-day checklist | — |
| [02_PROJECT_OVERVIEW.md](02_PROJECT_OVERVIEW.md) | Research motivation, objectives, scope | — |
| [03_SYSTEM_ARCHITECTURE.md](03_SYSTEM_ARCHITECTURE.md) | Component graph with real symbols | — |
| [04_REPOSITORY_STRUCTURE.md](04_REPOSITORY_STRUCTURE.md) | File-by-file navigation guide | — |
| [05_INSTALLATION_AND_ENVIRONMENT.md](05_INSTALLATION_AND_ENVIRONMENT.md) | Environment, CUDA, DirectML, verification | ✅ verified on this machine |
| [06_EXECUTION_GUIDE.md](06_EXECUTION_GUIDE.md) | Phase-by-phase execution | ✅ except dashboard (broken) |
| [DOCUMENTATION_VALIDATION.md](DOCUMENTATION_VALIDATION.md) | What was checked, what could not be | — |

---

## Concepts (`concepts/`)

Progressive mathematical and financial theory, each section tied to code that exists.

| File | Covers |
|---|---|
| [01_MATHEMATICAL_FOUNDATIONS.md](concepts/01_MATHEMATICAL_FOUNDATIONS.md) | Functions, sequences, derivatives, gradients, matrices, eigen-decomposition, numerical stability |
| [02_PROBABILITY_AND_STATISTICS.md](concepts/02_PROBABILITY_AND_STATISTICS.md) | Random variables, distributions, MLE, hypothesis tests, bootstrap, heteroskedasticity |
| [03_FINANCIAL_MARKETS.md](concepts/03_FINANCIAL_MARKETS.md) | Equities, indices, derivatives, VIX, NSE session structure, risk taxonomy |
| [04_FINANCIAL_TIME_SERIES.md](concepts/04_FINANCIAL_TIME_SERIES.md) | Stationarity, ACF/PACF, log returns, volatility clustering, structural breaks |
| [05_VOLATILITY_MODELLING.md](concepts/05_VOLATILITY_MODELLING.md) | Historical vol, RV, EWMA, ARCH/GARCH/EGARCH/GJR, HAR-RV, multi-step aggregation |
| [06_ECONOMETRICS.md](concepts/06_ECONOMETRICS.md) | AR/MA/ARMA/ARIMA, MLE constraints, diagnostics, Ljung–Box, ARCH-LM |
| [07_MACHINE_LEARNING.md](concepts/07_MACHINE_LEARNING.md) | Bias–variance, ridge/lasso, trees, boosting, importance, tuning |
| [08_DEEP_LEARNING.md](concepts/08_DEEP_LEARNING.md) | Backprop, optimisers, regularisation, MLP/RNN/LSTM/GRU/TCN |
| [09_TRANSFORMERS_AND_ATTENTION.md](concepts/09_TRANSFORMERS_AND_ATTENTION.md) | Q/K/V, scaled dot-product, patching, PatchTST, iTransformer, complexity |
| [10_TIME_SERIES_FOUNDATION_MODELS.md](concepts/10_TIME_SERIES_FOUNDATION_MODELS.md) | Pretraining, zero-shot, Chronos/TimesFM/Moirai, licences, feasibility |
| [11_BAYESIAN_MODELLING.md](concepts/11_BAYESIAN_MODELLING.md) | Priors, posteriors, latent states, online inference |
| [12_MARKET_REGIME_DETECTION.md](concepts/12_MARKET_REGIME_DETECTION.md) | HMMs, forward–backward, Viterbi, filtering vs smoothing, ex-ante rules |
| [13_CHANGE_POINT_DETECTION.md](concepts/13_CHANGE_POINT_DETECTION.md) | CUSUM, BOCPD, drift, detection delay |
| [14_PROBABILISTIC_FORECASTING.md](concepts/14_PROBABILISTIC_FORECASTING.md) | Quantiles, pinball loss, CRPS, calibration vs sharpness |
| [15_CONFORMAL_PREDICTION.md](concepts/15_CONFORMAL_PREDICTION.md) | Exchangeability, split/rolling conformal, coverage, temporal failure modes |
| [16_FINANCIAL_RISK_MEASUREMENT.md](concepts/16_FINANCIAL_RISK_MEASUREMENT.md) | VaR, ES, backtests, volatility targeting |
| [17_HARDWARE_ACCELERATION.md](concepts/17_HARDWARE_ACCELERATION.md) | CPU/GPU/NPU architecture, precision, ONNX, benchmarking |

## Implementation (`implementation/`)

How the existing code implements each stage.

| File | Maps to |
|---|---|
| [01_DATA_PIPELINE.md](implementation/01_DATA_PIPELINE.md) | `data/providers.py`, `alignment.py`, `download_data.py` |
| [02_DATA_VALIDATION.md](implementation/02_DATA_VALIDATION.md) | `data/validation.py`, `validate_data.py` |
| [03_FEATURE_ENGINEERING.md](implementation/03_FEATURE_ENGINEERING.md) | `features/returns.py`, `volatility.py`, `cross_asset.py`, `builder.py` |
| [04_TARGET_CONSTRUCTION.md](implementation/04_TARGET_CONSTRUCTION.md) | `targets/realised_volatility.py` |
| [05_DATA_SPLITTING.md](implementation/05_DATA_SPLITTING.md) | `FeatureBuilder.partition_splits`, `RobustTrainScaler` |
| [06_BASELINE_MODELS.md](implementation/06_BASELINE_MODELS.md) | `models/har.py`, `garch.py`, `run_baselines.py` |
| [07_MACHINE_LEARNING_MODELS.md](implementation/07_MACHINE_LEARNING_MODELS.md) | `models/ml_models.py`, `run_ml_experiments.py` |
| [08_DEEP_LEARNING_MODELS.md](implementation/08_DEEP_LEARNING_MODELS.md) | `models/deep_models.py`, `run_deep_experiments.py` |
| [09_FOUNDATION_MODELS.md](implementation/09_FOUNDATION_MODELS.md) | None — 📋 planned (with design) |
| [10_REGIME_DETECTION.md](implementation/10_REGIME_DETECTION.md) | `regimes/detector.py`, `evaluation.py`, `run_regime_experiments.py` |
| [11_UNCERTAINTY_AND_CALIBRATION.md](implementation/11_UNCERTAINTY_AND_CALIBRATION.md) | `uncertainty/conformal.py`, `run_uncertainty_experiments.py` |
| [12_FINANCIAL_RISK_PIPELINE.md](implementation/12_FINANCIAL_RISK_PIPELINE.md) | `uncertainty/risk_metrics.py`, `predict_live.py` |
| [13_EVALUATION_AND_BACKTESTING.md](implementation/13_EVALUATION_AND_BACKTESTING.md) | `models/evaluation.py` |
| [14_DASHBOARD.md](implementation/14_DASHBOARD.md) | `dashboard/app.py` — ❌ broken |
| [15_EXPERIMENT_TRACKING.md](implementation/15_EXPERIMENT_TRACKING.md) | `runs/`, `reports/`, `configs/experiments.yaml` |

## Hardware (`hardware/`)

Written against the machine actually detected: **Ryzen AI 7 350 (8C/16T), 16 GB RAM,
RTX 5060 Laptop 8 GB (CC 12.0), XDNA NPU `PCI\VEN_1022&DEV_17F0`, Windows 11 26300.**

| File | Covers |
|---|---|
| [01_SYSTEM_HARDWARE.md](hardware/01_SYSTEM_HARDWARE.md) | Verified inventory + software versions |
| [02_RYZEN_7_AI_CPU.md](hardware/02_RYZEN_7_AI_CPU.md) | Thread policy, BLAS, vectorisation, measured scaling |
| [03_RTX_5060_CUDA.md](hardware/03_RTX_5060_CUDA.md) | sm_120, AMP/BF16, TF32, pinned memory, profiling |
| [04_RYZEN_AI_NPU.md](hardware/04_RYZEN_AI_NPU.md) | What the NPU is, what actually ran, what is unverified |
| [05_RAM_AND_VRAM_MANAGEMENT.md](hardware/05_RAM_AND_VRAM_MANAGEMENT.md) | Budgets, OOM playbook, batching |
| [06_HARDWARE_RESOURCE_ALLOCATION.md](hardware/06_HARDWARE_RESOURCE_ALLOCATION.md) | Workload → device table and decision tree |
| [07_GPU_OPTIMISATION.md](hardware/07_GPU_OPTIMISATION.md) | Concrete optimisation steps and measurements |
| [08_NPU_DEPLOYMENT.md](hardware/08_NPU_DEPLOYMENT.md) | Torch → ONNX → DirectML/Vitis AI workflow |
| [09_ONNX_AND_QUANTISATION.md](hardware/09_ONNX_AND_QUANTISATION.md) | Graph, opsets, FP32/FP16/INT8, calibration, error |
| [10_PERFORMANCE_BENCHMARKING.md](hardware/10_PERFORMANCE_BENCHMARKING.md) | Fair CPU/GPU/NPU comparison methodology |

## Research (`research/`)

| File | Covers |
|---|---|
| [01_RESEARCH_OBJECTIVES.md](research/01_RESEARCH_OBJECTIVES.md) | Problem, questions, variables, metrics |
| [02_RESEARCH_HYPOTHESES.md](research/02_RESEARCH_HYPOTHESES.md) | H1–H7 with nulls, tests, confounders |
| [03_LITERATURE_REVIEW.md](research/03_LITERATURE_REVIEW.md) | Verified papers with links and reading order |
| [04_RESEARCH_GAPS.md](research/04_RESEARCH_GAPS.md) | Gaps, feasibility on this laptop |
| [05_EXPERIMENTAL_DESIGN.md](research/05_EXPERIMENTAL_DESIGN.md) | Protocol, purging, walk-forward |
| [06_ABLATION_STUDIES.md](research/06_ABLATION_STUDIES.md) | Structured ablation matrix |
| [07_STATISTICAL_INFERENCE.md](research/07_STATISTICAL_INFERENCE.md) | DM, block bootstrap, multiple comparisons |
| [08_RESEARCH_LIMITATIONS.md](research/08_RESEARCH_LIMITATIONS.md) | Honest limitations |
| [09_FUTURE_RESEARCH.md](research/09_FUTURE_RESEARCH.md) | Prioritised directions |

## Learning (`learning/`)

| File | Covers |
|---|---|
| [01_LEARNING_ROADMAP.md](learning/01_LEARNING_ROADMAP.md) | 12-week plan with code checkpoints |
| [02_PREREQUISITE_MATHEMATICS.md](learning/02_PREREQUISITE_MATHEMATICS.md) | Maths needed per model, ranked |
| [03_FINANCIAL_MATHEMATICS_ROADMAP.md](learning/03_FINANCIAL_MATHEMATICS_ROADMAP.md) | From returns to stochastic volatility |
| [04_MACHINE_LEARNING_ROADMAP.md](learning/04_MACHINE_LEARNING_ROADMAP.md) | Topic → file mapping |
| [05_PYTHON_AND_PYTORCH_ROADMAP.md](learning/05_PYTHON_AND_PYTORCH_ROADMAP.md) | Tooling drills |
| [06_RESEARCH_PAPER_READING.md](learning/06_RESEARCH_PAPER_READING.md) | How to read, sequenced list |
| [07_PRACTICAL_EXERCISES.md](learning/07_PRACTICAL_EXERCISES.md) | Three levels of exercises |
| [08_SELF_ASSESSMENT.md](learning/08_SELF_ASSESSMENT.md) | Questions + answers at the end |

## Operations (`operations/`)

| File | Covers |
|---|---|
| [01_COMMAND_REFERENCE.md](operations/01_COMMAND_REFERENCE.md) | Every real command, verified |
| [02_CONFIGURATION_REFERENCE.md](operations/02_CONFIGURATION_REFERENCE.md) | All YAML keys and their actual effect |
| [03_DATASET_REFERENCE.md](operations/03_DATASET_REFERENCE.md) | Real files, shapes, date ranges |
| [04_MODEL_REFERENCE.md](operations/04_MODEL_REFERENCE.md) | Consolidated model table |
| [05_TROUBLESHOOTING.md](operations/05_TROUBLESHOOTING.md) | Symptom → diagnosis → fix |
| [06_REPRODUCIBILITY.md](operations/06_REPRODUCIBILITY.md) | Seeds, hashes, exact reproduction |
| [07_TESTING.md](operations/07_TESTING.md) | 68 tests, what they cover, how to add |
| [08_UPGRADING_THE_PROJECT.md](operations/08_UPGRADING_THE_PROJECT.md) | Prioritised P0–P5 roadmap |

## Templates (`templates/`)

[EXPERIMENT_TEMPLATE.md](templates/EXPERIMENT_TEMPLATE.md) ·
[PAPER_READING_TEMPLATE.md](templates/PAPER_READING_TEMPLATE.md) ·
[MODEL_CARD_TEMPLATE.md](templates/MODEL_CARD_TEMPLATE.md) ·
[UPGRADE_PROPOSAL_TEMPLATE.md](templates/UPGRADE_PROPOSAL_TEMPLATE.md) ·
[BUG_REPORT_TEMPLATE.md](templates/BUG_REPORT_TEMPLATE.md) ·
[WEEKLY_PROGRESS_TEMPLATE.md](templates/WEEKLY_PROGRESS_TEMPLATE.md)

## Diagrams (`diagrams/`)

[architecture.mmd](diagrams/architecture.mmd) ·
[data_pipeline.mmd](diagrams/data_pipeline.mmd) ·
[model_pipeline.mmd](diagrams/model_pipeline.mmd) ·
[hardware_execution.mmd](diagrams/hardware_execution.mmd) ·
[research_workflow.mmd](diagrams/research_workflow.mmd)

Rendered versions are inlined in [03_SYSTEM_ARCHITECTURE.md](03_SYSTEM_ARCHITECTURE.md).

---

## Pre-existing documents (kept, not replaced)

| File | Content |
|---|---|
| [hypotheses.md](hypotheses.md) | Original H1–H7 pre-registration (Nov 2026). **Note:** H4 here is *foundation models*, which differs from how `reports/FINAL_REPORT.md` later reports H4 — see audit finding F3. |
| [sources.md](sources.md) | Data/library register. Versions in it are now stale — see F11 and [hardware/01_SYSTEM_HARDWARE.md](hardware/01_SYSTEM_HARDWARE.md) for current values. |
| [theory/phase0_returns_stylised_facts.md](theory/phase0_returns_stylised_facts.md) | Returns and stylised facts |
| [theory/phase1_data_providers.md](theory/phase1_data_providers.md) | Provider design |
| [theory/phase2_features_targets_leakage.md](theory/phase2_features_targets_leakage.md) | Features, targets, leakage tests |
| [theory/phase3_econometric_baselines.md](theory/phase3_econometric_baselines.md) | HAR/GARCH/EGARCH theory |
| [theory/phase4_feature_based_ml.md](theory/phase4_feature_based_ml.md) | ML theory |
| [theory/phase5_deep_sequence_models.md](theory/phase5_deep_sequence_models.md) | LSTM/PatchTST/iTransformer theory |
| [theory/phase6_regime_analysis.md](theory/phase6_regime_analysis.md) | Regime theory |
| [theory/phase7_uncertainty_calibration.md](theory/phase7_uncertainty_calibration.md) | Conformal + VaR theory |

These are the "teach as you build" notes written during each phase (Rule R12). The
`concepts/` directory here is broader and self-contained; the phase notes remain the
authoritative record of what was known at the time each phase ran.
