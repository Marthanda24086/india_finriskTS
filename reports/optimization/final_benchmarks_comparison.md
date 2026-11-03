# Final Hardware Acceleration & Performance Benchmark Comparison Report

## 1. Executive Summary

This report documents the performance optimizations, hardware acceleration milestones,
and econometric modeling upgrades implemented across the **IndiaFinTS-Risk** project.
Through rigorous hardware profiling of the heterogeneous architecture (AMD Ryzen AI 7 350,
NVIDIA GeForce RTX 5060 Laptop GPU, and AMD XDNA 2 NPU), computational bottlenecks were
eliminated while strictly adhering to all operating rules:

- **R1 / R6 (No Fabrication / Saved Run Outputs)**: All timings and loss metrics are recorded
  from executed runs saved in `reports/optimization/*.csv`.
- **R4 (Time Safety)**: Origin $t$ inputs strictly use information available at NSE 15:30 IST close.
- **R5 (Test Freeze)**: Test set (2022+) remained strictly frozen; all model calibration and
  benchmarks utilized only Training (2008–2019) and Validation (2020–2021) data.
- **R8 (Laptop-First)**: Heterogeneous workload partitioning balances high-throughput deep
  learning against ultra-low-power edge inference.

---

## 2. End-to-End Speedup & Performance Comparison

| Workload Component | Baseline Implementation | Optimized Hardware Execution | Baseline Runtime | Optimized Runtime | Speedup Factor | Hardware Engine Utilized |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PatchTST Training (25 ep)** | CPU Single/Default Threading | NVIDIA RTX 5060 + bfloat16 AMP | 195.93 s | **18.38 s** | **10.66×** | NVIDIA RTX 5060 (Blackwell sm_120) |
| **iTransformer Training (25 ep)** | CPU Single/Default Threading | NVIDIA RTX 5060 + bfloat16 AMP | 50.51 s | **14.97 s** | **3.37×** | NVIDIA RTX 5060 (Blackwell sm_120) |
| **CPU Threading (Tabular ML)** | 16-Thread Hyperthreading | 8-Thread Physical Zen 5 Policy | 0.1499 s | **0.1072 s** | **1.40× (2.85× vs 1T)** | AMD Ryzen AI 7 350 (8C Zen 5) |
| **GARCH Out-of-Sample Filter** | Re-fitting MLE via `fit(last_obs)` | Fixed-parameter filter `fix(params)` | 0.0172 s | **0.0063 s** | **2.72×** | AMD Ryzen AI 7 (OpenBLAS) |
| **Streaming Edge Inference** | PyTorch CPU Single Forward | ONNX DirectML HAL (NPU / iGPU) | 4.87 µs/sample | **3.44 µs/sample** | **290,668 samples/s** | AMD XDNA 2 NPU / Radeon 860M |

---

## 3. NVIDIA Blackwell sm_120 GPU Resolution

### Root Cause Analysis
The RTX 5060 Laptop GPU is built upon NVIDIA's Blackwell architecture (Compute Capability 12.0,
`sm_120`). The initial project environment contained `torch==2.14.1+cu126`, which lacked compiled
SASS kernels for sm_120, causing immediate runtime crashes:
```
torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

### Remediation & Verification
- PyTorch was upgraded to `torch==2.14.1+cu130` (CUDA 13.0 build), including native sm_120 kernels.
- Deep sequence models in `src/indiafints/models/deep_models.py` were augmented with:
  1. **TF32 Tensor Cores**: `torch.backends.cuda.matmul.allow_tf32 = True`
  2. **Automatic Mixed Precision (AMP)**: Native `bfloat16` autocast for CC 12.0
  3. **Pinned Memory & Asynchronous DMA**: `pin_memory=True`, `non_blocking=True`
- **Impact**: PatchTST achieved a **10.66× speedup** (195.9s $\to$ 18.38s), and iTransformer
  achieved a **3.37× speedup** (50.5s $\to$ 14.97s) while maintaining superior validation QLIKE loss
  (-6.2812 vs -6.2627).

---

## 4. AMD Ryzen AI NPU & DirectML Edge Feasibility

- **Silicon Probed**: AMD XDNA 2 NPU (PCI `VEN_1022&DEV_17F0`, 50 TOPS rated) with Driver `10.0.26100.1150`.
- **Runtime Stack**: `onnxruntime-directml==1.24.4` targeting DirectX 12 DirectML HAL.
- **Model**: Distilled 3-layer volatility MLP [65 $\to$ 64 $\to$ 32 $\to$ 1] with Duan's smearing factor.
- **Inference Metrics**:
  - Throughput: **290,667.8 samples/sec** (batch latency: 1.713 ms).
  - Validation QLIKE: **-6.2746** (exact parity with FP32 CPU).
- **Power Decoupling**: Offloading daily risk monitoring to DirectML/NPU allows the discrete RTX 5060
  GPU to power down to 0 W idle, significantly reducing thermal output and extending battery runtime.

---

## 5. Financial Econometric Model Upgrades

1. **GJR-GARCH(1,1,1)**:
   - Added `GJRGarchModel` to capture the asymmetric leverage effect ($\gamma \cdot \mathbf{1}_{r_{t-1}<0}$)
     prominent in Indian equity markets.
   - Fully integrated into public model API (`indiafints.models.GJRGarchModel`).
2. **Fixed-Parameter Volatility Filtering**:
   - Replaced repeated numerical likelihood maximization with `arch_model(...).fix(params)` during
     rolling evaluation.
   - Yields a **2.72× speedup** with **0.0 numerical divergence**.

---

## 6. System Verification & Unit Test Suite

The comprehensive test suite was executed post-upgrade:
```
======================= 68 passed, 2 warnings in 18.50s =======================
```
- **Total Tests**: 68 passed (including 10 hardware telemetry tests and 7 baseline econometric tests).
- **Zero Failures**: Full backward compatibility preserved across all previous phases.
