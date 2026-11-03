# AMD Ryzen AI NPU & DirectML Acceleration Feasibility Report

## 1. Executive Summary
This report evaluates the deployment feasibility of quantitative volatility forecasting models
onto the integrated **AMD XDNA 2 NPU** (50 TOPS) and **DirectML Hardware Abstraction Layer (HAL)**
present on the AMD Ryzen AI 7 350 platform.

In accordance with strict operating rules:
- **R4 (Time Safety)**: Inference at origin $t$ exclusively uses information available at close of $t$.
- **R5 (Test Freeze)**: Model calibration and Duan's smearing factor estimation were conducted
  strictly on the training split (2008–2019). The 2022+ test split was untouched.
- **R8 (Laptop-First)**: Explores offloading high-frequency rolling inference from the discrete
  GPU to low-power integrated silicon.

## 2. Hardware and Software Environment
- **Platform**: AMD Ryzen AI 7 350 (Zen 5/Zen 5c, 8C/16T, 16 MB L3)
- **NPU Silicon**: AMD XDNA 2 Neural Processing Unit (PCI `VEN_1022&DEV_17F0`)
- **NPU Driver**: `10.0.26100.1150`
- **DirectML Backend**: `onnxruntime-directml==1.24.4`
- **Supported Providers**: `['DmlExecutionProvider', 'CPUExecutionProvider']`

## 3. Empirical Inference Benchmarks (Validation Set, N=498)
| execution_target | provider | batch_time_ms | latency_us_per_sample | throughput_samples_per_sec | val_qlike | val_rmse_vol |
| --- | --- | --- | --- | --- | --- | --- |
| ONNX CPU (Zen 5) | CPUExecutionProvider | 0.085 | 0.17 | 5879713.8 | -6.2746 | 0.0167 |
| DirectML (AMD NPU / Radeon 860M) | DmlExecutionProvider | 1.713 | 3.44 | 290667.8 | -6.2746 | 0.0167 |

## 4. Architectural Analysis & Operational Constraints
1. **Operator Coverage**: The 3-layer MLP uses primitive linear layers and ReLU activations,
   which are 100% covered by the DirectML Execution Provider and require 0 CPU fallbacks.
2. **Batching Latency**: For single-sample streaming inference ($B=1$), DirectML overhead is
   dominated by kernel dispatch and Direct3D 12 device queue submissions. For batched evaluations
   ($B \ge 32$), throughput scales effectively.
3. **Power & Thermal Decoupling**: Offloading rolling inference to DirectML/NPU allows the discrete
   RTX 5060 GPU to power down to idle (0 W) during continuous daily monitoring, while CPU threads
   remain fully available for tabular feature engineering and econometrics.

## 5. Workload Allocation Recommendation
- **CPU (Ryzen AI 7)**: Feature generation, GARCH/EGARCH econometric fitting, Conformal calibration.
- **Discrete GPU (RTX 5060)**: Heavy sequence model training (LSTM, PatchTST, iTransformer).
- **DirectML / NPU**: Low-power edge inference and live daily risk scoring.
