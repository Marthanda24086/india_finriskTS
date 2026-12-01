# 17 — HARDWARE ACCELERATION

> **Status:** the concepts here are implemented in `src/indiafints/hardware/` and measured in
> `reports/optimization/`. All numbers below come from that repository output, produced on this
> machine on 2026-11-03. Hardware module detail is in `../hardware/`.

---

## 1. Three execution backends, three different machines

The most important idea in this file, stated first, because almost every misconception about
"using the NPU" comes from missing it:

> **A CPU, a GPU and an NPU are not interchangeable. They execute different instruction sets, have
> different memory spaces, and are programmed through different software stacks. "Moving a model to
> the NPU" is a compilation and deployment exercise, not a one-line device flag.**

| | CPU | NVIDIA GPU | AMD Ryzen AI NPU |
|---|---|---|---|
| Unit | ~8–16 fat cores, out-of-order, branch prediction | thousands of narrow lanes in SMs | a fixed-function matrix engine (XDNA) |
| Memory | DDR5, shared with OS, ~50–90 GB/s | GDDR7, dedicated VRAM, ~300+ GB/s | shares system memory |
| Programmed via | C/C++/NumPy/PyTorch CPU ops, BLAS, OpenMP | CUDA, cuBLAS, cuDNN, Tensor Cores | ONNX Runtime + a vendor execution provider (Vitis AI / QNN) after graph compilation |
| Strength | irregular, branchy, sequential, small data | dense parallel arithmetic, big matmuls | low-power, low-latency fixed-shape inference |
| Weakness | low arithmetic throughput | launch overhead dominates small work | no PyTorch autograd, no arbitrary ops, shape constraints |

CUDA code cannot run on the NPU. A PyTorch model cannot "fall back" to the NPU. And an ONNX model
compiled for the NPU cannot train.

---

## 2. CPU: why 8 threads beats 16

`reports/optimization/cpu_memory_benchmarks.csv` measures the same workload at increasing thread
counts:

| Threads | Time (s) | Speedup vs 1 |
|---|---|---|
| 1 | 0.3054 | 1.00× |
| 2 | 0.1742 | 1.75× |
| 4 | 0.1266 | 2.41× |
| **8** | **0.1072** | **2.85×** |
| 16 | 0.1499 | 2.04× |

The part is 8 cores / 16 threads (SMT). Going past the physical core count is 40 % **slower** than
8. Mechanisms:

1. **SMT contention** — two logical threads share one core's execution units and L1/L2. For
   BLAS-heavy, cache-bound work the second thread steals bandwidth from the first.
2. **Memory bandwidth saturation** — DDR5 at 16 GB total is the bottleneck once 8 cores are pulling
   data; more threads add queueing, not throughput.
3. **NUMA/thread-pool oversubscription** — BLAS libraries (OpenBLAS, MKL) each spawn their own pool;
   `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` disagreeing causes oversubscription.

This is why `ExecutionPolicy.max_cpu_threads = 8` and why the code sets the environment variables
*before* importing NumPy:

```python
# hardware/resource_manager.py — order matters
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
import numpy  # only now does it pick up the values
```

Amdahl's law explains the ceiling: with serial fraction $s$,
$$
S(N)=\frac{1}{s+(1-s)/N}.
$$
At $N=8$, $S=2.85$ implies $s\approx0.13$ — 13 % of this workload is inherently serial. That is
typical for pandas-heavy data work (index alignment, Python-level loops).

---

## 3. GPU: why a 5060 helps Transformers and not LSTMs

Measured, 25 epochs, same data:

| Model | CPU 8T | RTX 5060 BF16 | Ratio |
|---|---|---|---|
| LSTM | 11.84 s | 10.65 s | 0.91× |
| iTransformer | 50.51 s | 14.97 s | 3.37× |
| PatchTST | 195.93 s | 18.38 s | **10.66×** |
| Peak VRAM | — | 85 / 74 / 242 MiB | — |

The mechanism is **arithmetic intensity** — FLOPs per byte moved:

$$
\text{AI}=\frac{\text{FLOPs}}{\text{bytes}} .
$$

- An LSTM step is a $12\times48$ matmul = 1 152 MACs on 576 values. Tiny. The GPU spends ~5–10 µs
  launching a kernel to do ~1 µs of arithmetic, and it must do this 30 times per sample,
  sequentially.
- A Transformer block is one big batched matmul over `(batch×tokens, 64×128)` — thousands of
  independent MACs per launch. Launch overhead amortises.

**Roofline intuition:** if your kernel sits far left of the machine's ridge point, more compute units
cannot help. The correct conclusion is a *routing decision*, not an optimisation project: send
recurrent models to the CPU, attention models to the GPU.

### 3.1 Mixed precision on Blackwell

The RTX 5060 is Blackwell, compute capability (12, 0) — verified live. `torch 2.14.1+cu130` executes
real kernels on it (the older `+cu126` wheel in the docs cannot; PTX for `sm_120` is absent).

`_amp_dtype()` selects **BF16** at CC ≥ 8:
- BF16 has the same 8-bit exponent as FP32 → no `GradScaler`, no underflow.
- FP16's 10-bit mantissa is more precise but needs loss scaling; on a regression with losses ~1e-2
  it risks silence, not crash.

Gains come from tensor cores doing 2× rate at 16-bit. At these model sizes (30–60 k parameters) the
gain is mostly from memory traffic, not FLOPs — which is why PatchTST (many small matmuls over 72
tokens) benefits most.

### 3.2 CUDA timing discipline

`torch.cuda.synchronize()` before reading a timer is mandatory; CUDA is asynchronous, so without it
you time kernel *launch*, not execution. `hardware/benchmark.py` does this. Warm up for 3 iterations
before measuring (first call allocates and JITs).

---

## 4. NPU: what it is, and what this project actually measured

**Verified state of this machine (live probe, 4 Nov 2026):**

- `onnxruntime.get_available_providers()` → `['DmlExecutionProvider', 'CPUExecutionProvider']`
- **`VitisAIExecutionProvider` is NOT installed.**
- There is no evidence in the repository that any kernel executed on the NPU.

So `scripts/benchmark_amd_npu.py` measures **DirectML**, not the NPU (audit F14). DirectML is a
Windows abstraction that dispatches to *a* device — in practice the integrated Radeon, not XDNA.
The measured numbers (3.44 µs/sample, 290 668 samples/s, numerically identical QLIKE −6.2746 to the
CPU EP) are a real DirectML result, and at batch 498 DirectML took 1.713 ms vs the CPU EP's 0.085 ms
— i.e. **20× slower**.

The "50 TOPS" figure in `reports/optimization/hardware_report.json` is a **vendor rating typed into
the detector**, not a measurement (audit F13). Treat it as nominal.

### 4.1 What the NPU can and cannot do

| Can | Cannot |
|---|---|
| fixed-shape ONNX graph inference | training / autograd |
| quantised INT8/INT16 matmuls | dynamic shapes without recompilation |
| convolution, gemm, common elementwise ops | arbitrary Python, custom ops, `torch.*` calls |
| low power per inference | beat a GPU on throughput |

The honest framing for the documentation and for a viva: *the NPU is a deployment target for a
frozen model, and this project's models are small enough that the CPU already wins.* That is a
finding, not a failure.

### 4.2 The route, if you pursue it

```
PyTorch module
  → torch.onnx.export (static shapes, opset 17+)
  → onnx.checker / onnxruntime CPU EP numerical parity  (REQUIRED gate)
  → quantise: INT8 dynamic or static with a calibration set
  → Vitis AI / QNN compilation for the XDNA target
  → NPU inference; compare outputs and latency
```

Step 3 is non-negotiable: never compare a quantised NPU output against a float PyTorch output
without first proving the *float ONNX* matches PyTorch. Otherwise you cannot attribute an error to
quantisation. Full procedure: `../hardware/08_NPU_DEPLOYMENT.md`.

---

## 5. Memory hierarchy and why 16 GB is enough here

| Level | Size | Latency | Relevance |
|---|---|---|---|
| Registers | KB | 1 cycle | — |
| L1/L2 | 32 KB–1 MB/core | ~4–14 cycles | BLAS blocking |
| L3 | tens of MB, shared | ~40 cycles | pandas joins |
| DRAM | 16 GB | ~80 ns | dataset size |
| VRAM | 8 GB (5060) | ~400 ns, but 300+ GB/s | model + batch |
| SSD | TB | ~100 µs | parquet reads |

Measured peaks: 133 MB (feature build), 940 MB (LSTM on CPU), 2.1 GB (PatchTST on CPU), 242 MiB
VRAM. Everything fits with two orders of magnitude of headroom. The constraint on this project is
**sample size and statistics, not memory** — an unusual and worth-saying conclusion.

---

## 6. Choosing the device, as a rule

```
Is the model being trained?
├─ yes → parameters > ~1 M or sequence-parallel?
│         ├─ yes → GPU (BF16 autocast)
│         └─ no  → CPU (8 threads); GPU launch overhead will not pay
└─ no (inference) → is it a single forward pass per origin, batch ≥ 64?
          ├─ yes → GPU
          └─ no  → CPU; consider ONNX Runtime CPU EP for a 2–5× win on small MLPs
```

Implemented as `hardware/resource_manager.py` + `ExecutionPolicy`.

---

## 7. Benchmarking fairly

Six rules, all violated somewhere in student projects:

1. **Warm up** (≥3 iterations) before timing.
2. **Synchronise** the GPU before reading the clock.
3. **Repeat** (≥5 runs) and report median + IQR, not a single run.
4. **Hold the workload constant** — same batch, same epochs, same seed.
5. **Report peak memory**, not just time; a 10× speedup that OOMs is not a speedup.
6. **Check numerical equivalence** before comparing speeds. Faster + wrong is not faster.

`hardware/benchmark.py` implements 1, 2, 3 and 5; the comparison tables add 4 and 6.

---

## 8. What this means for the project's future work

| Task | Right device | Evidence |
|---|---|---|
| Data ingestion, features, HAR, GARCH | CPU | 0.004–0.055 s total |
| LightGBM / RF | CPU | 0.064 s; GPU histogram building is not worth the transfer |
| LSTM (30-step, 30 k params) | CPU | 1.10× faster than the GPU |
| PatchTST / iTransformer training | GPU | 10.66× / 3.37× |
| Foundation-model inference at 512 context | GPU (if it fits), else CPU | untested here |
| Frozen MLP inference at scale | CPU ONNX EP (or DirectML) | 0.085 ms vs 1.713 ms |
| NPU | unverified | provider not installed |

---

## 9. Exercises

1. **Amdahl.** Using the thread table, fit $s$ from two points and predict the 32-thread time.
   Compare with a measurement.
2. **Arithmetic intensity.** Compute FLOPs and bytes moved for one LSTM timestep and one
   Transformer block at batch 32. Which crosses the 5060's ridge point?
3. **Synchronisation.** Time a GPU matmul with and without `torch.cuda.synchronize()`. Explain the
   difference in one sentence.
4. **Precision drift.** Train PatchTST for 25 epochs in (a) FP32 CPU, (b) BF16 GPU. Compare final
   validation QLIKE. Is the drift smaller than the run-to-run seed variance?
5. **ONNX parity.** Export `mlp_onnx`'s model, run it under the CPU EP and under DirectML, and
   verify max absolute difference < 1e-5. Then quantise to INT8 and re-check. Report the error.

---

## 10. References

- Hennessy, J. & Patterson, D. (2019). *Computer Architecture: A Quantitative Approach*, 6th ed.
  Morgan Kaufmann.
- Williams, S., Waterman, A. & Patterson, D. (2009). Roofline: An Insightful Visual Performance Model
  for Multicore Architectures. *CACM* 52(4).
- Amdahl, G. (1967). Validity of the Single Processor Approach to Achieving Large Scale Computing
  Capabilities. AFIPS.
- NVIDIA (2025). *CUDA C++ Programming Guide*.
  <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- PyTorch (2026). *Automatic Mixed Precision* and *CUDA semantics*.
  <https://pytorch.org/docs/stable/amp.html>, <https://pytorch.org/docs/stable/notes/cuda.html>
- ONNX Runtime (2026). *Execution Providers*.
  <https://onnxruntime.ai/docs/execution-providers/>
- AMD (2026). *Ryzen AI Software* documentation. <https://ryzenai.docs.amd.com/>

---

## 11. Where to go next

The concept sequence ends here. Continue with the implementation files, starting at
[../implementation/01_DATA_PIPELINE.md](../implementation/01_DATA_PIPELINE.md), or jump to the
hardware handbook at [../hardware/01_SYSTEM_HARDWARE.md](../hardware/01_SYSTEM_HARDWARE.md).
