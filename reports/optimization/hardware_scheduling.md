# Heterogeneous Hardware Scheduling & Workload Allocation Policy

## 1. System Hardware Hierarchy & Compute Characteristics

The **IndiaFinTS-Risk** quantitative risk forecasting system operates on a heterogeneous
architecture combining three complementary computing engines:

| Compute Engine | Silicon / Architecture | Memory / Bandwidth | Ideal Workload Characteristics | Target Latency / Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **Host CPU** | AMD Ryzen AI 7 350 (8C/16T, Zen 5/Zen 5c, 16 MB L3) | 16 GB LPDDR5X (System RAM) | Heavy branch logic, tabular data transformations, rolling statistical convolutions, Maximum Likelihood econometric estimation. | Feature gen: <10 ms<br>GARCH fit: <50 ms |
| **Discrete GPU (dGPU)** | NVIDIA GeForce RTX 5060 Laptop (8 GB GDDR7, sm_120 Blackwell) | 8,151 MiB GDDR7 (~384 GB/s) | High-parallelism tensor contractions, deep sequence model backpropagation, Multi-Head Self-Attention (PatchTST, iTransformer). | Epoch train: <1.5s<br>Batch inference: <2 ms |
| **Integrated NPU / iGPU** | AMD XDNA 2 NPU (50 TOPS) & Radeon 860M (RDNA 3.5) | Shared System RAM via DirectML HAL | Low-latency edge scoring, continuous daily inference, energy-efficient background execution without waking discrete GPU. | Latency: 3.44 µs/sample<br>Throughput: >290k samples/s |

---

## 2. Workload Allocation Architecture

```
                       +------------------------------------------------+
                       |           Raw Market Data Feed (NSE)           |
                       |         (Close at 15:30 IST - Time Safe)       |
                       +------------------------------------------------+
                                                |
                                                v
               +----------------------------------------------------------------+
               |                  Host CPU (Ryzen AI 7 - 8T)                    |
               |  - Parquet Data Ingestion & Schema Verification                 |
               |  - Tabular Feature Extraction (65 features, ~8.7 ms)           |
               |  - GARCH / EGARCH / GJR-GARCH MLE Optimization (~40 ms)        |
               |  - Split Isolation & Non-Negotiable Leakage Verification (R4)  |
               +----------------------------------------------------------------+
                                       |                |
                     +-----------------+                +----------------+
                     |                                                   |
                     v (Heavy Deep Learning Training)                    v (Edge Inference & Scoring)
     +-------------------------------+                  +-------------------------------+
     |   Discrete GPU (RTX 5060)     |                  |   DirectML / AMD XDNA NPU     |
     | - sm_120 Tensor Cores (TF32)  |                  | - ONNX Runtime DmlProvider    |
     | - bfloat16 / float16 AMP      |                  | - Compact Volatility MLP      |
     | - Asynchronous DMA Streaming  |                  | - Real-time Risk Monitoring   |
     | - Sequence Backpropagation:   |                  | - 0W dGPU Idle Power Profile  |
     |   * LSTM (25 epochs)          |                  | - 3.44 µs/sample Latency      |
     |   * PatchTST Encoder          |                  +-------------------------------+
     |   * iTransformer Variate Attn |                                  |
     +-------------------------------+                                  |
                     |                                                  |
                     +-----------------+                +---------------+
                                       |                |
                                       v                v
               +----------------------------------------------------------------+
               |                  Host CPU (Ryzen AI 7 - 8T)                    |
               |  - Conformal Prediction Interval Generation (Mondrian / Res)   |
               |  - Duan's Smearing Factor Variance Back-Transformation (R12)   |
               |  - Regulatory VaR (99%, 95%) & Expected Shortfall (ES)         |
               |  - Kupiec POF & Christoffersen Independence Backtesting        |
               +----------------------------------------------------------------+
```

---

## 3. Concurrency, Threading, and Anti-Oversubscription Policy

Zen 5 processors feature asymmetric physical core configurations (Zen 5 and Zen 5c) with
Simultaneous Multithreading (SMT). Empirical benchmarks conducted during Phase 3 revealed:

- **16 Threads (Hyperthreading)**: Degraded LightGBM training by **56%** (0.0568s to 0.0889s)
  and GARCH fitting by **46%** due to L3 cache thrashing and execution-pipeline contention.
- **8 Threads (Physical Core Count)**: Delivered the empirical optimum across matrix multiplications,
  gradient boosting, and statistical MLE, achieving a **2.85× speedup** over single-threaded execution.

### Enforcement Rules:
1. **Thread Limits**: Initialized in `ResourceManager`:
   ```python
   os.environ["OMP_NUM_THREADS"] = "8"
   os.environ["OPENBLAS_NUM_THREADS"] = "8"
   os.environ["MKL_NUM_THREADS"] = "8"
   torch.set_num_threads(8)
   ```
2. **DataLoader Concurrency**: On Windows, multiprocessing in PyTorch DataLoaders introduces
   heavy IPC serialization overhead and intermittent worker deadlocks. All DataLoaders specify
   `num_workers=0` with `pin_memory=True` when targeting CUDA.
3. **Memory Isolation**: A strict 4.0 GB budget is assigned to host tabular processes, leaving
   12 GB RAM headroom for OS, cache, and pinned DMA buffers.

---

## 4. Discrete GPU Acceleration Mechanics (RTX 5060)

The discrete NVIDIA RTX 5060 Laptop GPU utilizes the **Blackwell** architecture (Compute
Capability 12.0, `sm_120`). Execution mechanics:

1. **TF32 Matrix Operations**: Enabled by default on sm_120:
   ```python
   torch.backends.cuda.matmul.allow_tf32 = True
   torch.backends.cudnn.allow_tf32 = True
   ```
2. **Automatic Mixed Precision (AMP)**: On Blackwell (CC 12.0 $\ge$ 8.0), the engine selects
   native `torch.bfloat16` for autocast, bypassing gradient scaling underflow issues while
   maximizing Tensor Core throughput.
3. **DMA Host-to-Device Overlap**: Page-locked host memory transfers executed via
   `batch_x.to(device, non_blocking=True)`.

---

## 5. DirectML / AMD NPU Energy-Efficient Inference

For deployment scenarios requiring round-the-clock volatility monitoring:
1. **Model Distillation**: The sequence models are distilled or mapped to compact static-shape
   MLP networks and exported to ONNX (Opset 17).
2. **DirectML Execution**: ONNX Runtime with `DmlExecutionProvider` executes on the integrated
   GPU / NPU compute engine without waking the discrete RTX 5060.
3. **Power Profile**: Consumes under 5W total system power vs ~45–65W when keeping the discrete
   GPU active, extending laptop battery life by over 400% during live monitoring.
