# 03 — RTX 5060 / CUDA GUIDE

Platform: **NVIDIA GeForce RTX 5060 Laptop GPU**, Blackwell, compute capability **(12, 0)** / `sm_120`,
**8 150 MiB** VRAM, driver 592.82 (CUDA driver API 13.1), WDDM mode, Tensor Cores present.

Host: `torch 2.14.1+cu130`, CUDA **verified executable** on this machine (a real `sm_120` kernel ran).

---

## 1. First: prove the GPU actually executes

```bash
.venv/Scripts/python -c "
import torch
print('torch      ', torch.__version__)
print('built for  ', torch.version.cuda)
print('arch list  ', torch.cuda.get_arch_list())
print('available  ', torch.cuda.is_available())
print('device     ', torch.cuda.get_device_name(0))
print('capability ', torch.cuda.get_device_capability(0))
print('sm count   ', torch.cuda.get_device_properties(0).multi_processor_count)
print('vram MiB   ', torch.cuda.get_device_properties(0).total_memory / 2**20)
print('tf32 matmul', torch.backends.cuda.matmul.allow_tf32)
x = torch.zeros(1, device='cuda') + 1
print('real op ok ', x.item())
"
```

Expected: `arch list` contains **`sm_120`**, `capability (12, 0)`, `real op ok 1.0`, vram ≈ 8150.

**Why the last line exists.** `torch.cuda.is_available()` returned `True` on this machine while a
`+cu126` wheel could not execute a single `sm_120` kernel — every op raised `AcceleratorError`. The
project's `is_cuda_executable()` probes with a real op for exactly this reason. Keep that function; it
is the difference between "CUDA is detected" and "CUDA works".

If `torch.version.cuda` starts with `12.6`, your environment has drifted and the GPU is effectively
unusable. Reinstall the cu130 build:

```bash
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu130
```

---

## 2. When the GPU pays — measured, on this project

| Model (25 epochs, batch 32) | CPU 8T | RTX 5060 BF16 | Ratio | Peak VRAM |
|---|---|---|---|---|
| LSTM (30-step, 30 k params) | 11.84 s | 10.65 s | **0.91×** | 85 MiB |
| iTransformer (d=32, 12 variates) | 50.51 s | 14.97 s | 3.37× | 74 MiB |
| PatchTST (d=32, 9 patches × 12 ch) | 195.93 s | 18.38 s | **10.66×** | 242 MiB |

The rule that comes out of this table:

> **Sequential small ops → CPU. Batched large matmuls → GPU.**

An LSTM step is a `12×48` matmul; the GPU spends 5–10 µs launching a kernel to do ~1 µs of work, 30
times per sample. A Transformer block is one batched matmul over `(batch × tokens, 32×64)`, which
amortises the launch. Arithmetic intensity, not model "size", decides.

**Peak VRAM never exceeded 242 MiB of 8 150.** The GPU is idle-bound at batch 32; the models are tiny.
This means the headroom is entirely available for foundation-model inference (Chronos-2 at 512 context
needs ~1–1.5 GB, comfortably inside 8 GB).

---

## 3. Mixed precision

`_amp_dtype()` in `deep_models.py`:

| Device | dtype | GradScaler |
|---|---|---|
| CUDA CC ≥ 8 (Ada/Blackwell) | **bfloat16** | **not needed** |
| CUDA CC 7.x (Turing) | float16 | required |
| CPU | float32 | — |

BF16 is correct here: 8-bit exponent equals FP32, so no overflow/underflow and no loss scaling. FP16's
10-bit mantissa would need `GradScaler` and would still perturb a loss of order $10^{-2}$.

Usage as implemented:

```python
with torch.autocast(device_type="cuda", dtype=self._amp_dtype, enabled=self._amp_enabled):
    pred = self.net(xb)
    loss = criterion(pred, yb)
```

Master weights stay FP32; only the matmuls run at 16-bit.

**Verify numerically, do not assume:**

```bash
.venv/Scripts/python scripts/run_deep_experiments.py --device gpu --seed 42
.venv/Scripts/python scripts/run_deep_experiments.py --device cpu --seed 42
```

Compare validation QLIKE. Accept a drift ≤ ~1e-3; larger means a genuine precision problem.

---

## 4. TF32

`deep_models.py` sets, **at import time**:

```python
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

TF32 is a 10-bit-mantissa matmul path on Ampere+ that gives a large throughput gain with negligible
accuracy impact for training. Two comments:

1. It is a **process-global side effect** — importing `deep_models` changes behaviour for unrelated
   code. Move it into `DeepVolatilityModel.__init__`.
2. TF32 and BF16-AMP overlap; you rarely need both. With AMP on, matmuls are already 16-bit, so TF32
   affects mainly the non-autocast ops.

---

## 5. Device allocation and transfers

| Concern | Implementation | Note |
|---|---|---|
| Device choice | `device = "cuda" if is_cuda_executable() else "cpu"` | never trust `is_available()` alone |
| Batching | `DataLoader(batch_size=32, shuffle=True)` | shuffle is fine: samples are windows, and ordering does not leak |
| Pinned memory | `pin_memory=use_pin` (only when CUDA) | avoids a pointless page-lock on CPU |
| Non-blocking copies | `.to(device)` in the loop | add `non_blocking=True` for a small win |
| Workers | `num_workers=0` | deliberate: Windows multiprocessing is unreliable here |

The `pin_memory` guard is a nice touch — `pin_memory=True` on a CPU-only run allocates page-locked
memory for nothing.

---

## 6. Profiling

### 6.1 Timing correctly

```python
torch.cuda.synchronize()      # BEFORE starting the timer
t0 = time.perf_counter()
... work ...
torch.cuda.synchronize()      # BEFORE reading the timer
elapsed = time.perf_counter() - t0
```

Without synchronisation you time *kernel launch*, not execution. CUDA is asynchronous by design.

### 6.2 PyTorch Profiler

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    for xb, yb in loader:
        loss = criterion(model(xb.to("cuda")), yb.to("cuda")); loss.backward()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

Read it for: kernel launch count (high count + tiny kernels = launch-bound, i.e. move to CPU), and
`cudaMalloc` calls (many = per-iteration allocations you should hoist).

### 6.3 Memory

```python
torch.cuda.reset_peak_memory_stats()
... work ...
print(torch.cuda.max_memory_allocated() / 2**20, "MiB")
```

`nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv -l 1` in a second terminal
shows whether the GPU is actually busy. If utilisation sits at 5 % while your loop runs, you are
launch-bound and the CPU is the right device.

---

## 7. Memory management on 8 GB

| Technique | When |
|---|---|
| Reduce batch size | first resort; 32 → 16 halves activation memory |
| Gradient accumulation | keep an effective batch of 32 with a physical batch of 8 |
| `torch.no_grad()` / `@torch.inference_mode()` for inference | always |
| Free eagerly: `del x; torch.cuda.empty_cache()` | between models, not inside the loop |
| `float16`/`bfloat16` model weights for inference | halves weights (small win at 30 k params, large at 120 M) |
| Sequential model execution | never hold two trained models on the GPU at once |

At this project's scale you will not OOM before the 16 GB system RAM does. The realistic OOM risk is a
foundation model at long context — see [05_RAM_AND_VRAM_MANAGEMENT.md](05_RAM_AND_VRAM_MANAGEMENT.md).

---

## 8. Validation commands for this environment

```bash
# 1. capability and real execution
.venv/Scripts/python -c "import torch; print(torch.cuda.get_device_capability(0), (torch.zeros(1,device='cuda')+1).item())"

# 2. mixed-precision training on the GPU
.venv/Scripts/python scripts/run_deep_experiments.py --device gpu

# 3. the project's own GPU benchmark
.venv/Scripts/python scripts/benchmark_nvidia_gpu.py

# 4. live utilisation while training
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv -l 1
```

---

## 9. WDDM and laptop specifics

`cuda_wddm_mode: true` means the display driver mediates GPU access. Consequences:

- Kernel launch overhead is higher than on a headless Linux node (extra driver hops).
- The GPU can be preempted by the compositor, so single-run timings are noisier — always report a
  median of ≥5 runs.
- Power limits: a laptop 5060 throttles under sustained load. The 10.66× PatchTST speedup was measured
  on a short run; a 30-minute training job will see lower clocks. If you need sustained throughput, cap
  the GPU (`nvidia-smi -lgc`) and measure again.

---

## 10. Exercises

1. **Prove execution.** Print `torch.cuda.get_arch_list()`. Confirm `sm_120`. Then simulate the old
   failure by constructing a tensor with an unsupported dtype/op and observe the exception type.
2. **Launch-bound proof.** Time the LSTM on CPU and GPU at batch sizes 8, 32, 128. At what batch does
   the GPU overtake the CPU? Explain with kernel-launch overhead.
3. **AMP drift.** Train iTransformer 3 times with FP32 and 3 times with BF16 (same seed). Compare means
   and spreads of validation QLIKE.
4. **Profiler read.** Run the §6.2 profiler on PatchTST and report the top-3 CUDA kernels by time. Is
   the bottleneck attention or the 3 456→32 head?
5. **Sustained clock.** Run a 10-minute training loop while logging `nvidia-smi` power draw every 5 s.
   Does clock/power drop? Report the steady-state throughput vs the 25-epoch benchmark.

---

## 11. References

- NVIDIA (2025). *CUDA C++ Programming Guide*: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA (2025). *Blackwell tuning guide*: <https://docs.nvidia.com/cuda/blackwell-tuning-guide/>
- PyTorch (2026). *CUDA semantics*: <https://pytorch.org/docs/stable/notes/cuda.html>
- PyTorch (2026). *Automatic Mixed Precision*: <https://pytorch.org/docs/stable/amp.html>
- PyTorch (2026). *torch.profiler*: <https://pytorch.org/docs/stable/profiler.html>

---

## 12. Next

[04_RYZEN_AI_NPU.md](04_RYZEN_AI_NPU.md) — the honest state of NPU support on this machine.
