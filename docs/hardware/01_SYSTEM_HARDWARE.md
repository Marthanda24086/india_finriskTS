# 01 — SYSTEM HARDWARE

> **Everything in §2 was read from the live machine on 4 November 2026.** Where a value comes from
> `reports/optimization/hardware_report.json` instead of a live probe, that is stated. Values that are
> *nominal vendor figures typed into the detector* rather than measured are marked **NOMINAL**
> (audit F13).

---

## 1. How this page was produced

```bash
.venv/Scripts/python -c "import torch, platform; print(platform.platform()); \
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
powershell -NoProfile -Command "Get-CimInstance Win32_Processor | Select Name,NumberOfCores,NumberOfLogicalProcessors"
powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion"
powershell -NoProfile -Command "Get-PnpDevice -Class ComputeAccelerator | Select FriendlyName,InstanceId,Status"
.venv/Scripts/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

The project wraps most of this in `src/indiafints/hardware/hardware_detector.py` (`HardwareDetector`),
which is convenient — but read §5 before trusting its output.

---

## 2. Verified inventory

### 2.1 Operating system

| Item | Value |
|---|---|
| OS | Microsoft Windows 11 Pro for Workstations |
| Version / build | 10.0.26300 |
| Architecture | 64-bit |
| System RAM | 16.0 GB (physical) |
| Free disk (C:) | ~305 GB |
| Free disk (D:) | ~390 GB |

Windows-specific consequence: `DataLoader(num_workers>0)` is unreliable here, so
`DeepVolatilityModel` hardcodes `num_workers=0`. Do not "optimise" that without testing on this OS.

### 2.2 CPU — AMD Ryzen AI 7 350 w/ Radeon 860M

| Item | Value | Source |
|---|---|---|
| Model | **AMD Ryzen AI 7 350 w/ Radeon 860M** | `Win32_Processor` |
| Microarchitecture | Zen 5 / Zen 5c hybrid (x86-64) | vendor documentation |
| Physical cores | **8** | `NumberOfCores` |
| Logical threads | **16** (SMT) | `NumberOfLogicalProcessors` |
| L2 cache | 8 192 KB total | `hardware_report.json` |
| L3 cache | 16 384 KB | `hardware_report.json` |
| Max clock | reported as 2 000 MHz — **treat as the base clock, not boost**; the detector does not read boost | `hardware_report.json` |
| SIMD | AVX2, AVX-512F, x86-64-v2/v3 | `hardware_report.json` |
| BLAS backend | OpenBLAS 0.3.34 (via SciPy) | probed |
| Default OpenBLAS threads | **16** | probed — this is why `ExecutionPolicy` overrides it to 8 |

**The single most important fact on this page:** 8 physical cores, 16 logical. Benchmarks show that
using all 16 threads is **40 % slower** than using 8 (§4). Every thread setting in the project follows
from this.

### 2.3 Discrete GPU — NVIDIA GeForce RTX 5060 Laptop GPU

| Item | Value | Source |
|---|---|---|
| Architecture | **Blackwell**, compute capability **(12, 0)** / `sm_120` | live probe |
| VRAM | **8 150 MiB (~8 GB)** | NVML |
| Driver | 592.82, CUDA driver API 13.1 | NVML |
| Tensor Cores | present | NVML |
| WDDM mode | true | NVML |
| **torch build** | **2.14.1+cu130** | live probe |
| **CUDA kernels executable** | **True** — `torch.zeros(1, device="cuda") + 1` returns 1.0 | live probe |

**Version correction you must know:** the repository's `docs/sources.md` and
`reports/optimization/hardware_report.json` both record `2.14.1+cu126` and state that CUDA falls back
to CPU because CC 12.0 exceeds a cu126 build's maximum. **That is out of date.** The installed wheel is
`+cu130`, which contains `sm_120` SASS, and CUDA works (audit F11). If a future `uv sync` downgrades
you to a `cu126` wheel, the GPU silently stops being usable — which is exactly why
`is_cuda_executable()` exists.

### 2.4 Integrated GPU — AMD Radeon 860M

| Item | Value |
|---|---|
| Name | AMD Radeon(TM) 860M Graphics |
| Architecture | RDNA 3.5 (vendor) |
| Driver | 32.0.22042.8003 |
| Relevance | **the likely actual target of `DmlExecutionProvider`** — see §5 and audit F14 |

### 2.5 NPU — AMD XDNA 2

| Item | Value | Source |
|---|---|---|
| Device | "NPU Compute Accelerator Device", PnP class `ComputeAccelerator` | `Get-PnpDevice` |
| PCI ID | `PCI\VEN_1022&DEV_17F0` | PnP instance ID |
| Driver | 32.0.203.329 (provider AMD) | `hardware_report.json` |
| Architecture | AMD XDNA 2 | vendor documentation |
| Rated peak | 50 TOPS — **NOMINAL vendor rating, not measured** | `hardware_report.json` |
| Copilot+ compatible | true (vendor) | `hardware_report.json` |
| **ONNX Runtime providers available** | `['DmlExecutionProvider', 'CPUExecutionProvider']` | **live probe** |
| **Vitis AI Execution Provider installed** | **NO** | live probe |

The last row is the operative one: **there is no software path from PyTorch to this NPU installed on
this machine.** Everything labelled "NPU" in the project's benchmarks is DirectML. See
[04_RYZEN_AI_NPU.md](04_RYZEN_AI_NPU.md).

### 2.6 Software stack

| Package | Verified version | Recorded in `docs/sources.md` | Drift |
|---|---|---|---|
| Python | 3.12.13 (CPython, MSC v.1944) | 3.12.13 | ✅ |
| torch | **2.14.1+cu130** | 2.14.1+cu126 | ❌ **stale** |
| numpy | **2.5.4** | 2.4.2 | ❌ stale |
| pandas | **3.1.0** | 3.0.1 | ❌ stale |
| scipy | **1.18.1** | 1.17.1 | ❌ stale |
| statsmodels | **0.15.0** | 0.14.6 | ❌ stale |
| yfinance | **1.7.0** | 1.2.0 | ❌ stale |
| onnxruntime | 1.24.4 (DirectML build) | 1.24.4 | ✅ |
| lightgbm | 4.7.0 | 4.7.0 | ✅ |
| scikit-learn | 1.9.1 | 1.9.1 | ✅ |
| arch | 8.0.0 | 8.0.0 | ✅ |
| **streamlit** | **not installed** | claimed in README | ❌ **missing** |
| Windows SmartAppControl | **active** | recorded | ✅ |

---

## 3. What this hardware can and cannot do for this project

| Workload | Best device | Measured evidence |
|---|---|---|
| Parquet I/O, feature build | CPU | 0.039 s / 0.009 s |
| HAR-RV, GARCH, EGARCH fitting | CPU | 0.004 / 0.040 / 0.055 s |
| LightGBM, Random Forest | CPU | 0.064 s |
| LSTM (30-step, 30 k params) | **CPU** | 11.84 s CPU vs 10.65 s GPU (0.91×) |
| PatchTST training | **GPU** | 195.9 s → 18.4 s (10.66×) |
| iTransformer training | GPU | 50.5 s → 15.0 s (3.37×) |
| ONNX MLP inference (batch 498) | **CPU EP** | 0.085 ms vs DirectML 1.713 ms |
| Foundation-model inference | GPU if it fits, else CPU | untested here |
| NPU | **no path installed** | Vitis AI EP absent |

---

## 4. The thread-count fact that governs everything

| Threads | Time (s) | vs 1 |
|---|---|---|
| 1 | 0.3054 | 1.00× |
| 2 | 0.1742 | 1.75× |
| 4 | 0.1266 | 2.41× |
| **8** | **0.1072** | **2.85×** |
| 16 | 0.1499 | 2.04× |

Implication: `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=8`, set **before** importing NumPy.
`hardware/resource_manager.py` does this; the environment's default is 16, so anything that imports
NumPy first gets the slower configuration.

---

## 5. Caveat: the detector types some values instead of measuring them

`HardwareDetector.detect_amd_npu` assigns

```python
pci_id = "PCI\\VEN_1022&DEV_17F0"
tops   = 50
```

unconditionally whenever *any* Windows device name matches `NPU|Compute Accelerator`. `detect_cpu`
infers "Zen 5" from the substring `"AI 7"`, and `detect_nvidia_gpu` maps compute capability to an
architecture name via hand-written branches.

So `hardware_report.json` contains values that were **typed, not read** (audit F13). They happen to be
correct for this machine — I verified the PCI ID, the 8/16 core count and the CC (12,0) independently
above — but the code would print the same NPU numbers on a machine without one.

**For documentation purposes:** cite the live probes in §2, not the JSON, and treat `rated_peak_tops`
as a marketing figure.

---

## 6. Exercises

1. **Reproduce the inventory.** Run the five shell commands in §1 and diff against §2. Any drift beyond
   patch versions indicates a changed environment.
2. **Prove the sm_120 point.** Print `torch.cuda.get_arch_list()` and confirm `sm_120` appears. Then
   explain why `torch.cuda.is_available()` alone is not sufficient evidence.
3. **Thread sweep.** Reproduce the §4 table with `scripts/benchmark_cpu_threading.py` and add a
   32-thread row. Compare with Amdahl's prediction at $s=0.13$.
4. **NPU reality check.** Run
   `.venv/Scripts/python -c "import onnxruntime as ort; print(ort.get_available_providers())"`.
   Confirm `VitisAIExecutionProvider` is absent and write down what would have to be installed.
5. **Fix the detector.** Make `detect_amd_npu` read the PCI ID from `Win32_PnPEntity` and rename
   `tops` to `vendor_nominal_tops`. Add a test that fails if the value is hardcoded.

---

## 7. Next

[02_RYZEN_7_AI_CPU.md](02_RYZEN_7_AI_CPU.md) — how to actually use these 8 cores.
