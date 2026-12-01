# 07 — GPU OPTIMISATION GUIDE

Starting point, measured on this machine (25 epochs, batch 32):

| Model | CPU 8T | GPU BF16 | Speedup | VRAM |
|---|---|---|---|---|
| LSTM | 11.84 s | 10.65 s | 0.91× | 85 MiB |
| iTransformer | 50.51 s | 14.97 s | 3.37× | 74 MiB |
| PatchTST | 195.93 s | 18.38 s | **10.66×** | 242 MiB |

The goal of this file is to raise the two Transformer numbers without breaking numerical comparability,
and to explain why the LSTM number should be *left alone*.

---

## 1. Baseline discipline

Before optimising anything, record:

```
device, dtype, batch_size, epochs, seed, torch.__version__, torch.version.cuda,
compute_capability, peak_vram_mib, wall_time_s (median of 5), val_qlike
```

`hardware/benchmark.py` implements warm-up + sync + repetition. Use it; do not hand-time.

---

## 2. Optimisation checklist, in value order

### 2.1 Fix the model before fixing the machine (highest value)

| Change | Expected effect | Risk |
|---|---|---|
| **Channel-independent head** for PatchTST (replace `Linear(3456→32)` with per-patch `Linear(32→1)`) | fewer parameters (110 k → ~1 k in the head), less overfitting, and it becomes *the paper's* model | changes the reported number; must be documented as a correction |
| **Early stopping** (patience 5, restore best) | avoids training past convergence; typically 20–40 % less time | needs a validation split inside train |
| **LR schedule** (cosine or `ReduceLROnPlateau`) | usually 1–3 % better QLIKE at equal epochs | one more hyper-parameter |
| **Longer context with patching** (lookback 120, patch 10 → 12 tokens) | where attention could actually pay off | more memory, longer epochs |

The 10.66× GPU speedup is already good; the *model* is the weak link. Optimise the architecture first.

### 2.2 Batch size

```python
# measure the plateau, do not guess
for bs in (16, 32, 64, 128):
    ...time 5 epochs...
```

At 242 MiB peak you have ~30× headroom, so batch 128 is free memory-wise. Expect throughput to improve
until the GPU saturates, then flatten. Larger batches usually need a small LR increase to match
small-batch accuracy.

### 2.3 Mixed precision (already on)

BF16 autocast at CC ≥ 8. Verify it is actually active:

```python
print(torch.is_autocast_enabled("cuda"), model._amp_enabled, model._amp_dtype)
```

If `_amp_dtype` is `float32`, AMP is off — check `use_amp=True` and the compute capability branch.

### 2.4 Data pipeline

| Change | Effect here |
|---|---|
| `pin_memory=True` (already, CUDA only) | small, correct |
| `non_blocking=True` on `.to(device)` | small win, free |
| `num_workers>0` | **do not** — Windows + this project is unreliable |
| Pre-convert the whole dataset to a single tensor on the device | eliminates per-batch copies; only if the dataset fits (2 840×30×12×4 B ≈ 4 MB — **it does**) |

That last one is the biggest free win available: the entire training set is 4 MB, so you can move it to
the GPU once instead of 89 times per epoch.

```python
X_all = dataset.X.to(device)     # (2840, 30, 12) -> 4 MB
y_all = dataset.y.to(device)
# then slice batches with randperm indices; no DataLoader at all
```

### 2.5 Kernel fusion / compile

```python
model = torch.compile(model)     # PyTorch 2.x
```

On small models the compile time often exceeds the runtime saved. Measure; if the model trains in 18 s,
a 30 s compile is a loss unless you amortise it over many runs. Verdict for this project: **skip**.

### 2.6 Avoid per-iteration allocations

```python
# BAD: new tensor every step
loss_total = loss_total + loss

# GOOD
running += loss.item()
```

Also avoid `torch.zeros(...)` inside the forward pass; allocate once in `__init__` if the shape is
fixed.

---

## 3. Profiling the actual bottleneck

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    for _ in range(20):
        xb, yb = next(iter(loader))
        loss = criterion(model(xb.to("cuda")), yb.to("cuda"))
        loss.backward(); opt.step(); opt.zero_grad()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
```

Read three things:

1. **`cuda_time_total` distribution.** If one kernel (e.g. `ampere_sgemm`) dominates, you are
   compute-bound and already near optimal. If hundreds of tiny kernels appear, you are launch-bound —
   move to CPU or increase batch.
2. **`# of Calls`.** For PatchTST you expect roughly `layers × (qkv + attn + ffn)` kernels per forward.
   Thousands of calls for a 124 k-parameter model is the launch-overhead signature.
3. **`Self CPU time` vs `Self CUDA time`.** High CPU time with low CUDA time means the host is the
   bottleneck (data loading, Python loop).

---

## 4. Numerical equivalence check

After *any* optimisation, re-verify accuracy:

```bash
python scripts/run_deep_experiments.py --device cpu --seed 42
python scripts/run_deep_experiments.py --device gpu --seed 42
diff <(grep QLIKE reports/tables/phase5_deep_results.md) ...
```

Tolerance: |ΔQLIKE| ≤ 1e-3. Beyond that, something in the fast path is wrong (a different reduction
order is fine; a different model is not).

**Caution:** CPU and GPU floating-point reductions differ, so exact equality is not expected even
without changes. Establish the baseline device-to-device spread *before* optimising, then compare your
optimised run against that spread, not against zero.

---

## 5. What not to do

| Anti-optimisation | Why |
|---|---|
| Move the LSTM to the GPU | measured 0.91× — the GPU is slower |
| `num_workers=4` on Windows | worker startup + pickling dominates a 4 MB dataset |
| `torch.compile` on a 15-second job | compile cost exceeds the saving |
| Bigger model to "use the GPU" | more parameters on 2 840 samples = worse generalisation, not better speed |
| `CUDA_LAUNCH_BLOCKING=1` in a benchmark | serialises everything; only for debugging |
| Timing without `synchronize()` | measures launch, not work |

---

## 6. A realistic optimisation plan for this project

| Step | Change | Expected | Effort |
|---|---|---|---|
| 1 | Record the baseline (§1) properly, median of 5 | — | 20 min |
| 2 | Preload the dataset onto the device (§2.4) | 5–15 % faster | 20 min |
| 3 | `non_blocking=True` | 1–3 % | 2 min |
| 4 | Early stopping | 20–40 % less time, maybe better QLIKE | 1 h |
| 5 | Channel-independent PatchTST head | **the result changes meaning** | 2 h |
| 6 | Batch 64 + LR 1.5e-3 | unknown, measure | 30 min |
| 7 | Longer context (lookback 120) | the real test of attention | 2 h + compute |

Steps 1–3 are safe. Steps 4–7 change results and therefore require the frozen-test discipline: tune on
validation, report once on test.

---

## 7. Commands for this machine

```bash
# baseline
python scripts/run_deep_experiments.py --device cpu
python scripts/run_deep_experiments.py --device gpu

# project benchmark harness
python scripts/benchmark_nvidia_gpu.py

# live utilisation during training
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l 1

# verify sm_120 and real execution
python -c "import torch; print(torch.cuda.get_arch_list()); print((torch.zeros(1,device='cuda')+1).item())"
```

---

## 8. Exercises

1. **Profile it.** Run §3 on PatchTST. Report the top-3 kernels and the total call count. Is it
   launch-bound or compute-bound?
2. **Preload.** Implement §2.4 and measure the speedup for all three architectures. Which benefits most?
3. **Batch sweep.** Sweep batch ∈ {16,32,64,128} for iTransformer, reporting time/epoch, samples/s and
   peak VRAM. Where is the plateau?
4. **AMP off.** Force `use_amp=False` and compare QLIKE and time. Quantify what BF16 buys.
5. **Early stopping.** Implement it and report the best epoch per architecture. Does the LSTM converge
   before 25?

---

## 9. Next

[08_NPU_DEPLOYMENT.md](08_NPU_DEPLOYMENT.md) — the PyTorch → ONNX → accelerator pipeline.
