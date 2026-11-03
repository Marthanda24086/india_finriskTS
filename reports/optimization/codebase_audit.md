# IndiaFinTS-Risk: Comprehensive Codebase, Hardware, and Architecture Audit

**Audit Date**: November 3, 2026  
**Auditor**: Principal ML Systems Engineer, Quantitative Researcher & Performance Optimization Specialist  
**Target Repository**: `d:\india_finriskTS`  
**Git Branch**: `opt/hardware-acceleration` (branched from `master` commit `a09ad61`)  
**Operating Charter**: `AGENTS.md` (Rules R1–R12: Non-negotiable time safety, test lock, zero fabrication)

---

## 1. Executive Summary

An exhaustive technical, mathematical, and computational audit of the **IndiaFinTS-Risk** equity volatility forecasting and risk quantification system was conducted across all subsystems: data ingestion, feature engineering, statistical baselines, machine learning, deep sequence modeling, regime classification, conformal uncertainty calibration, and risk metrics backtesting.

The system's econometric foundations and time-safety protections (Rule R4 and Rule R5) are rigorous: strict chronological splits, leak-free scaling, Duan smearing re-transformations, and proxy-robust QLIKE evaluation are implemented correctly. However, from a **heterogeneous computing, hardware acceleration, and software architecture** standpoint, several significant bottlenecks, hardware under-utilization patterns, and research opportunities were identified:

1. **GPU Acceleration Blocked (High Priority)**: The system possesses an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7 VRAM, Blackwell architecture / Compute Capability 12.0 `sm_120`), but the installed PyTorch wheel (`2.14.1+cu126`) only compiles kernels up to `sm_90`. PyTorch falls back entirely to CPU, where LSTM training takes **11.84 seconds** (over **184× slower** than LightGBM).
2. **Untapped AMD XDNA 2 NPU (High Priority)**: The laptop features an AMD Ryzen AI 7 350 processor with a dedicated `NPU Compute Accelerator Device` (PCI ID `1022:17F0`, driver `32.0.203.329`, up to 50 TOPS). No ONNX Runtime or NPU execution provider is currently integrated.
3. **CPU Thread Oversubscription (Medium Priority)**: OpenBLAS (via NumPy/SciPy) defaults to 16 threads, while PyTorch deep sequence models hardcode 8 threads, and Random Forest hardcodes `n_jobs=-1`. Concurrent execution causes thread contention and context-switching overhead on the 8-core / 16-thread Zen 5 processor.
4. **Missing Foundation Model Implementations (Medium Priority)**: Pre-registered hypothesis H4 postulated that zero-shot time-series foundation models (Chronos, TimesFM, Moirai) would not beat local models, but no unified abstraction or inference runner exists in `src/indiafints/models/` for foundation models.
5. **Lack of Interactive Dashboard (Medium Priority)**: While static figures and markdown tables exist, there is no interactive operational dashboard for monitoring real-time market regimes, conformal bands, and hardware metrics.

---

## 2. Existing System Architecture & Data Flow

```
                                      DATA INGESTION (CPU)
               Yahoo Finance API / NSE India CSV Import (^NSEI, ^NSEBANK, ^INDIAVIX)
                                               │
                                               ▼
                                   DATA VALIDATION & AUDIT
                  DataValidator: 9-point checks (OHLC validity, stale runs, duplicates)
                                               │
                                               ▼
                                      CALENDAR ALIGNMENT
                 AlignedDailyData: strict forward-lag, no price backfilling, staleness flags
                                               │
                                               ▼
                                     FEATURE ENGINEERING
                FeatureBuilder: 65 features (returns, momentum, volatility, cross-asset)
                TargetBuilder: 6 targets (5-day RV, log-RVOL, parkinson, garman_klass)
                                               │
                                               ▼
                                   LEAKAGE-FREE SPLITTING
                Train (2008–2019, N=2869) | Val (2020–2021, N=498) | Test (2022–2026, N=1187)
                RobustTrainScaler: Median & IQR fitted STRICTLY on training partition
                                               │
                                               ▼
                              MODEL ESTIMATION & INFERENCE PIPELINE
    ┌───────────────────────┬──────────────────────────┬────────────────────────────┐
    ▼                       ▼                          ▼                            ▼
Econometric Baselines   Linear & Tree ML           Deep Sequence Models         Foundation Models
• HAR-RV (OLS)          • Ridge, Lasso             • LSTM (2-layer, H=48)       • Chronos-Bolt /
• GARCH(1,1)-t          • ElasticNet               • PatchTST (Patch L=6, S=3)    TimesFM (Pending)
• EGARCH(1,1)-t         • LightGBM, Random Forest  • iTransformer (Variate-Attn)
    │                       │                          │                            │
    └───────────────────────┴────────────┬─────────────┴────────────────────────────┘
                                         ▼
                               DUAN SMEARING FACTOR
                     Variance re-transformation: RV = exp(2y) * smearing_factor
                                         │
                                         ▼
                               EVALUATION & BENCHMARKING
                  QLIKE Loss (Patton 2011) + Diebold-Mariano test (Newey-West MA(4))
                                         │
                                         ▼
                           EX-ANTE REGIME CLASSIFICATION
                    RegimeDetector: Calm (<15.90) | Normal | Turbulent (≥21.03)
                                         │
                                         ▼
                             UNCERTAINTY & RISK BACKTESTING
             • Split & Rolling Conformal Predictors (W=252) on log-RVOL scale
             • 1-day Value-at-Risk & Expected Shortfall (Kupiec POF & Christoffersen CC)
                                         │
                                         ▼
                               REPORTING & VISUALIZATION
              Markdown tables in reports/tables/, 300-DPI charts in reports/figures/
```

---

## 3. Detailed Subsystem Audit & Findings

### 3.1 Data Ingestion & Preprocessing
- **Source**: `src/indiafints/data/` (`providers.py`, `validation.py`, `alignment.py`, `preprocessing.py`).
- **Strengths**:
  - Implements SHA-256 data manifest verification (`data/raw/manifest.json`).
  - Strict calendar alignment policy: returns are never forward-filled; secondary series (India VIX) allow at most 3-day forward fill with explicit boolean staleness indicators (`*_is_stale`).
  - Mathematical correctness: logarithmic returns $r_t = \ln(P_t / P_{t-1})$ protect against compounding distortions.
- **Weaknesses**:
  - Parquet loading currently reads entire tables into memory before slicing dates rather than using PyArrow dataset pushdown filters (`filters=[("Date", ">=", start)]`).

### 3.2 Feature Engineering & Scaler Isolation
- **Source**: `src/indiafints/features/` (`builder.py`, `returns.py`, `volatility.py`, `cross_asset.py`).
- **Strengths**:
  - Every feature includes explicit `available_at` timing metadata (e.g. `t_close_1530_IST`), guaranteeing that no evening or overseas data leaks into daytime signals.
  - `RobustTrainScaler` computes median and IQR strictly on `train` partition; `validation` and `test` are transformed without re-estimating scale parameters.
  - Features are pre-computed and stored on disk in columnar Parquet format (`data/processed/`), enabling instant loading in $0.0389$ seconds.
- **Weaknesses**:
  - Feature calculations in Pandas create multiple intermediate DataFrame copies during concatenation (`pd.concat([df_ret, df_vol, df_cross], axis=1)`), temporarily doubling memory usage during construction.

### 3.3 Econometric Baseline Models
- **Source**: `src/indiafints/models/har.py`, `garch.py`.
- **Strengths**:
  - `HarRvModel` provides dual modes (`log` with Duan smearing vs. `variance` OLS), correctly matching Corsi (2009).
  - Multi-step GARCH(1,1) correctly aggregates variance over horizon $h=5$ using recursive conditional expectations rather than naive multiplication by 5.
  - EGARCH uses 250-path simulation filtering to account for the non-linear exponential variance recursion.
- **Weaknesses / Bottlenecks**:
  - In `GarchBaselineModel.predict()`, out-of-sample forecasting calls `am.fit(last_obs=N)` on every single predict invocation. This re-runs optimization routines even though model parameters were already fit in `fit()`.

### 3.4 Machine Learning Models
- **Source**: `src/indiafints/models/ml_models.py`.
- **Strengths**:
  - Implements regularized linear models (Ridge, Lasso, ElasticNet) and tree ensembles (LightGBM, Random Forest).
  - Computes Duan's non-parametric smearing factor $\mathbb{E}[\exp(2e)]$ on training residuals to correct for Jensen's inequality bias.
- **Weaknesses**:
  - Windows SmartAppControl blocks `sklearn.ensemble._hist_gradient_boosting._binning.pyd` when imported from non-standard venv paths on Windows. While `models/__init__.py` uses lazy loading and `tests/conftest.py` adds skip guards, native tree execution on Windows requires whitelisted execution or LightGBM-first defaults.
  - Random Forest hardcodes `n_jobs=-1`, which spawns 16 threads while OpenBLAS simultaneously runs 16 threads, inducing thread thrashing.

### 3.5 Deep Sequence Models & PyTorch Hardware Utilization
- **Source**: `src/indiafints/models/deep_models.py`.
- **Strengths**:
  - Implements modern architectures: LSTM, PatchTST (channel-independent patch Transformer), and iTransformer (variate-attention Transformer).
  - Uses `SequenceDataset` for rolling window lookbacks ($L=30$).
  - `is_cuda_executable()` gracefully falls back to CPU when CUDA execution fails.
- **Critical Performance Weaknesses**:
  1. **Blackwell GPU Incompatibility**: Installed PyTorch (`2.14.1+cu126`) lacks SASS kernels for Compute Capability 12.0 (`sm_120`). Consequently, all deep learning models run on the CPU.
  2. **CPU Execution Speed**: 25 epochs of LSTM training takes **11.84 seconds** on CPU.
  3. **No Automatic Mixed Precision (AMP)**: Training uses pure FP32 with `torch.float32`. Enabling FP16/BF16 with `torch.amp.autocast` will dramatically reduce memory bandwidth and accelerate training on RTX 5060 Tensor Cores once enabled.
  4. **No Pinned Memory or Non-Blocking Transfers**: `DataLoader` uses `pin_memory=False` and synchronous `.to(device)` transfers.
  5. **Hardcoded Threading**: `torch.set_num_threads(8)` is called unconditionally at line 15 of `deep_models.py`, bypassing any global execution policy.

### 3.6 Uncertainty Calibration & Risk Backtesting
- **Source**: `src/indiafints/uncertainty/conformal.py`, `risk_metrics.py`.
- **Strengths**:
  - Split and Rolling Conformal Prediction ($W=252$) are implemented on the $\ln(\text{RVOL})$ scale, ensuring variance lower bounds remain strictly positive upon exponentiation.
  - Kupiec POF and Christoffersen CC likelihood ratio tests check both unconditional coverage and violation independence.
- **Performance Findings**:
  - Conformal rolling inference executes in $0.0564$ seconds ($21,030$ ops/sec).
  - Risk backtests execute in $0.14$ ms per test ($8.3 \times 10^6$ ops/sec).

---

## 4. Hardware Discovery & Heterogeneous Mapping

The discovered hardware profile is summarized below:

| Subsystem | Exact Hardware SKU / Specification | Architecture / Capabilities | Workload Assignment |
|---|---|---|---|
| **CPU** | AMD Ryzen AI 7 350 w/ Radeon 860M | 8 Cores / 16 Threads, Zen 5, AVX2, AVX-512 | Data IO, Features, GARCH, LightGBM, VaR, Backtesting |
| **System RAM** | 16.0 GB DDR5 | Dual-channel, ~10 GB available to user processes | High-efficiency columnar storage, Parquet streaming |
| **Discrete GPU** | NVIDIA GeForce RTX 5060 Laptop GPU | 8,151 MiB GDDR7, Blackwell, CC 12.0 (`sm_120`), 592.82 driver | Deep sequence training (LSTM, PatchTST, iTransformer), AMP |
| **Integrated GPU** | AMD Radeon(TM) 860M Graphics | RDNA 3.5, driver 32.0.22042.8003 | Secondary graphics display, optional OpenCL/DirectML inference |
| **NPU** | NPU Compute Accelerator Device | AMD XDNA 2 Neural Processing Unit, Driver 32.0.203.329, 50 TOPS | Compact quantised model inference (INT8/FP16 ONNX) |

---

## 5. Measured Baseline Performance (Phase 2 Deliverable)

Real, measured execution benchmarks on actual historical data (recorded in `reports/optimization/baseline_benchmarks.csv`):

| Component | Hardware Device | Samples Processed | Execution Duration | Peak Working RAM | Throughput |
|---|---|---|---|---|---|
| **Data Loading** | CPU (PyArrow Parquet) | 4,554 rows | 0.0389 s | 102.9 MB | 117,019 rows/s |
| **Feature Generation** | CPU (NumPy/Pandas) | 4,619 rows (65 feats) | 0.0087 s | 133.3 MB | 528,218 rows/s |
| **HAR-RV Estimation** | CPU (Statsmodels OLS) | 4,056 rows | 0.0043 s | 241.2 MB | 272,949 obs/s |
| **GARCH(1,1)-t** | CPU (ARCH package) | 3,367 rows | 0.0402 s | 242.5 MB | 12,391 obs/s |
| **EGARCH(1,1)-t Sim** | CPU (250 simulation paths) | 2,969 + 100 rows | 0.0552 s | 244.0 MB | 1,813 obs/s |
| **LightGBM Training** | CPU (OpenMP 16 threads) | 4,056 rows (200 trees) | 0.0643 s | 262.1 MB | 18,454 obs/s |
| **LSTM Deep Training** | CPU (8 PyTorch threads) | 71,725 tokens (25 eps) | **11.8436 s** | 940.1 MB | 6,056 tokens/s |
| **Rolling Conformal** | CPU (NumPy quantile buffer) | 1,187 test obs | 0.0564 s | 940.4 MB | 21,030 obs/s |
| **VaR / ES Backtest** | CPU (Vectorized NumPy / SciPy)| 1,187 test obs | **0.000142 s** | 940.5 MB | 8,366,225 obs/s |

---

## 6. Audit Findings Classification

Each audit finding is classified according to operational priority and research impact:

### Category A: Critical & High-Priority Optimisations
1. **[HIGH-1] PyTorch CUDA Enablement for Blackwell RTX 5060**:
   - *Problem*: PyTorch 2.14.1+cu126 fails on Compute Capability 12.0, forcing deep learning to run on CPU (11.84s per run).
   - *Fix*: Install or configure PyTorch with CUDA 13.0+ or compatible Blackwell preview wheel (`pip install torch --index-url https://download.pytorch.org/whl/cu130`), or enable JIT PTX forward compatibility (`CUDA_FORCE_PTX_JIT=1`).
2. **[HIGH-2] Hardware Diagnostics & Resource Manager Module**:
   - *Problem*: Hardware parameters and device choices are hardcoded or scattered across files without central resource management.
   - *Fix*: Implement `src/indiafints/hardware/` (`hardware_detector.py`, `resource_manager.py`, `cpu_monitor.py`, `gpu_monitor.py`, `npu_monitor.py`).
3. **[HIGH-3] Centralized CPU Thread Policy & Oversubscription Prevention**:
   - *Problem*: OpenBLAS, PyTorch, and LightGBM spawn competing thread pools, exhausting CPU caches.
   - *Fix*: Use `threadpoolctl` and environment policies (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) bounded dynamically based on physical core counts (8 cores).
4. **[HIGH-4] AMD Ryzen AI NPU ONNX Runtime Inference**:
   - *Problem*: AMD NPU is detected in Device Manager but has no software integration in the Python environment.
   - *Fix*: Export compact models (MLP, small LSTM) to ONNX, benchmark ONNX CPU vs. DirectML/NPU execution, and measure latency/accuracy trade-offs.

### Category B: Medium-Priority Improvements
5. **[MED-1] GARCH Predict Optimization (In-Sample Parameter Reuse)**:
   - *Problem*: `GarchBaselineModel.predict()` refits ARCH models when filtering out-of-sample data.
   - *Fix*: Cache estimated model parameters and run fixed-parameter variance filtering.
6. **[MED-2] Time-Series Foundation Model Integration**:
   - *Problem*: Pre-registered hypothesis H4 requires empirical testing of zero-shot foundation models (Chronos-Bolt or TimesFM).
   - *Fix*: Add `src/indiafints/models/foundation.py` with sequential model loading and strict memory bounds.
7. **[MED-3] Interactive Hardware & Risk Performance Dashboard**:
   - *Problem*: Visual analytics exist only as static PNGs; no live UI displays hardware utilization, conformal bounds, and regime indicators.
   - *Fix*: Implement a lightweight web dashboard (Streamlit or Dash) displaying real-time system gauges, model comparisons, and risk backtests.

### Category C: Optional Research Extensions
8. **[OPT-1] Adaptive Model Routing by Market Regime**:
   - *Opportunity*: Automatically route forecasts to Ridge in Calm regimes, LightGBM in Normal regimes, and LSTM in Turbulent regimes.
9. **[OPT-2] Int8 Quantisation vs. FP32 Conformal Coverage Audit**:
   - *Opportunity*: Test whether INT8 post-training quantisation preserves empirical coverage of conformal prediction intervals.

---

## 7. Prioritised Implementation Roadmap

```
Phase 0: Complete Codebase Audit & Hardware Discovery [COMPLETED]
         - Deliverable: reports/optimization/codebase_audit.md
         - Deliverable: reports/optimization/hardware_report.json
         - Deliverable: reports/optimization/baseline_benchmarks.csv

Phase 1: Hardware Diagnostic Module (src/indiafints/hardware/)
         - Implement hardware_detector.py, resource_manager.py, cpu_monitor.py, gpu_monitor.py, npu_monitor.py
         - Automated detection of Zen 5 CPU, RTX 5060, Radeon 860M, and XDNA 2 NPU

Phase 2: CPU Thread Management & Memory Optimization
         - Configurable execution policy avoiding thread contention
         - Memory-efficient streaming and caching

Phase 3: NVIDIA RTX 5060 GPU Acceleration & AMP Integration
         - Resolve Blackwell sm_120 PyTorch compatibility
         - Implement Automatic Mixed Precision (FP16/BF16) and benchmark training speedup

Phase 4: AMD Ryzen AI NPU Feasibility & ONNX Model Export
         - ONNX export of compact volatility networks
         - Benchmark CPU vs. DirectML/NPU execution and record limitations

Phase 5: Time-Series Foundation Model Integration (Hypothesis H4 Testing)
         - Implement unified foundation model wrapper (Chronos-Bolt / TimesFM)
         - Benchmark zero-shot forecasting against Random Forest and HAR-RV baselines

Phase 6: Interactive Hardware & Risk Performance Dashboard
         - Implement live dashboard with system gauges, forecast bands, and regime displays
```
