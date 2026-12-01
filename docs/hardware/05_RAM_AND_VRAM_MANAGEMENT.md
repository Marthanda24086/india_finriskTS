# 05 — RAM AND VRAM MANAGEMENT

Two pools, very different sizes:

| Pool | Total | Realistic budget for Python | Bottleneck? |
|---|---|---|---|
| System RAM (DDR5, shared with iGPU/NPU) | **16.0 GB** | **~6 GB** (Windows + browser + IDE take the rest) | **yes** — this is the binding constraint |
| VRAM (RTX 5060) | **8 150 MiB** | ~7.5 GB | no, at current model sizes |

Peak measured usage in this project: **133 MB** (features), **940 MB** (LSTM on CPU), **2.1 GB**
(PatchTST on CPU), **242 MiB** VRAM. Everything fits. The point of this document is to keep it that way
when you add foundation models.

---

## 1. Measured memory map

| Stage | Peak RSS | Notes |
|---|---|---|
| Raw parquet load (3 files) | ~120 MB | pandas overhead dominates the 12 MB of data |
| Aligned panel | ~150 MB | 4 619 × 23 |
| Feature build (65 features) | **133 MB** | `pd.concat` of three frames |
| Scaled + raw + target parquets (all splits) | 103 MB | 4 554 × 65 × 8 bytes ≈ 2.4 MB of floats |
| HAR fit | <150 MB | statsmodels adds little |
| GARCH fit | <200 MB | `arch` builds arrays per iteration |
| LightGBM 200 trees | <300 MB | histogram bins |
| LSTM 25 epochs (CPU) | **940 MB** | activations for 30-step sequences dominate |
| PatchTST 25 epochs (CPU) | **2.1 GB** | 9 patches × 12 channels × 32 dims of attention state |
| LSTM inference | <300 MB | `no_grad` |

**Why 2.1 GB for a 124 k-parameter model?** Activations, not weights. Each of 2 840 windows × 30
timesteps × 12 features holds intermediate tensors for backprop; PyTorch keeps the autograd graph for
the whole batch.

---

## 2. Rules that keep the CPU side safe

### 2.1 Load only what you need

```python
pd.read_parquet(path, columns=["ret_lag0", "cross_vix_level"])   # not the whole 65 again
```

`run_ml_experiments.py` loads 6 parquets at once (train/val × raw/scaled/targets). That is ~100 MB, so
fine — but if you add a 4th split or 500 features, load lazily.

### 2.2 Never concatenate in a loop

```python
# WRONG: quadratic copying, the classic OOM
frames = []
for chunk in chunks:
    frames = pd.concat([frames, chunk])      # re-allocates every iteration

# RIGHT
frames = [f for f in chunks]
df = pd.concat(frames, ignore_index=True)    # one allocation
```

The project's `pd.concat([df_ret, df_vol, df_cross], axis=1)` is a single call — correct.

### 2.3 Free between models

```python
del model, preds
gc.collect()
```

Especially important for `DeepVolatilityModel`, whose `self.net` holds a full autograd-adjacent graph
until it is dropped. After training, wrap inference in `@torch.inference_mode()` to avoid keeping a
graph at all.

### 2.4 Cast to float32 for deep models

`SequenceDataset` already does `torch.tensor(X, dtype=torch.float32)`. If you ever pass float64 (the
pandas default), you double memory and slow the matmuls.

---

## 3. VRAM rules

At 30 k–124 k parameters, VRAM is not a concern; **batch size and sequence length are**. The formula to
remember:

$$
\text{activation memory}\approx B \times T \times d \times L \times 4\ \text{bytes} \times k
$$

with $k\approx3$–5 for autograd. For PatchTST: $B{=}32$, tokens $=9\times12{=}108$, $d{=}32$, $L{=}2$ →
$32\times108\times32\times2\times4\times4\approx3.5$ MB per block of activations. Tiny. The 242 MiB peak
is dominated by CUDA context and cuBLAS workspaces, not the model.

### 3.1 If you do OOM

In order:

1. Halve the batch size (32 → 16).
2. Gradient accumulation to keep the effective batch:
   ```python
   loss = criterion(...) / accum_steps; loss.backward()
   if step % accum_steps == 0: optimizer.step(); optimizer.zero_grad()
   ```
3. Shorten context (30 → 20) — costs information, so last.
4. `torch.cuda.empty_cache()` between models.
5. Switch the model to BF16 weights for inference only.

### 3.2 Monitoring

```bash
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv -l 1
```

```python
torch.cuda.reset_peak_memory_stats()
# ... work ...
print(torch.cuda.max_memory_allocated()/2**20, "MiB peak")
```

`max_memory_allocated` (PyTorch allocator) and `nvidia-smi memory.used` (driver) differ; the driver
number includes the CUDA context (~300–600 MB) and is the one that decides OOM.

---

## 4. The real risk: foundation models

Chronos-2 is 120 M parameters. FP32 weights ≈ 0.48 GB; with activations at 512 context and batch 8,
expect **1–1.5 GB VRAM** or **2–3 GB RAM** on CPU. That fits — but only one model at a time.

Rules for that experiment:

- Load one model, run all origins, `del model`, then load the next.
- Never hold Chronos-2 and a fine-tuned copy simultaneously.
- Use `torch.inference_mode()`.
- Prefer batch 8–32 forward passes over 1 187 single-sample calls (halves wall time, same memory).

If a 330 M model (TimesFM 3.0) is attempted: ~1.3 GB FP32 weights alone, ~3 GB with activations. On
this 16 GB machine that is feasible on CPU but leaves little for Windows. Do it with the browser
closed and expect swap pressure.

---

## 5. Batch-size selection procedure

Do not guess; measure once and record it.

```python
def find_max_batch(model, sample_x, start=8, cap=512):
    b = start
    while b <= cap:
        try:
            xb = sample_x.repeat(b, *([1]*(sample_x.dim()-1))).to(next(model.parameters()).device)
            with torch.inference_mode():
                model(xb)
            torch.cuda.synchronize()
            b *= 2
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return b // 2
    return cap
```

Then check *throughput*, not just fit: doubling the batch usually improves samples/s up to a plateau,
after which it is a waste of memory. At this project's scale you will hit the plateau before the
memory limit.

---

## 6. Windows-specific memory notes

- **Working set vs commit charge.** Windows will happily let you commit 20 GB of virtual memory and then
  thrash. Watch *commit charge* in Task Manager, not just "In Use".
- **Page file.** With 16 GB and a 2 GB PatchTST run, the page file is doing real work. Leave it
  system-managed.
- **Shared GPU memory.** On WDDM, half the system RAM (up to ~8 GB) can be used as shared GPU memory.
  If `nvidia-smi` shows memory beyond 8 150 MiB, that is shared memory — 5–10× slower than VRAM. Treat
  it as a warning sign, not headroom.
- **The iGPU steals RAM.** The Radeon 860M has no dedicated VRAM; it carves out a fixed aperture
  (typically 512 MB–2 GB) from the 16 GB. So your effective CPU budget is closer to 14 GB than 16.

---

## 7. Symptom → cause table

| Symptom | Likely cause | Fix |
|---|---|---|
| `RuntimeError: CUDA out of memory` at batch 32 | context or model size grew | halve batch, or check `max_memory_allocated` |
| System becomes unresponsive, disk thrashing | commit charge exceeded | reduce batch/context; close the browser |
| `MemoryError` in pandas | `concat` in a loop | single `concat`, or `columns=` subset |
| RSS climbing every epoch | tensors retained (e.g. appending loss tensors with graphs) | `loss.item()`, not `loss` |
| GPU shows 0 % utilisation but training is slow | launch-bound (see [03](03_RTX_5060_CUDA.md)) | move to CPU |
| `nvidia-smi` memory > 8 150 MiB | shared GPU memory in use | reduce batch; models are too big for VRAM |

---

## 8. Exercises

1. **Measure your own map.** Reproduce §1 with `psutil.Process().memory_info().rss` sampled every
   second during each stage. Which stage is your peak?
2. **Prove activations dominate.** Train the LSTM with batch 8, 32 and 128 on the GPU, recording
   `max_memory_allocated`. Show that memory scales linearly in batch while parameters stay constant.
3. **`no_grad` win.** Time and measure LSTM inference with and without `torch.inference_mode()`. Report
   both memory and latency.
4. **Find the max batch.** Run §5 on PatchTST, then report throughput (samples/s) at each batch. Where
   is the plateau?
5. **Foundation-model budget.** Estimate RAM for Chronos-2 at context 512, batch 8, and verify by
   actually loading it. Report the difference between estimate and measurement.

---

## 9. Next

[06_HARDWARE_RESOURCE_ALLOCATION.md](06_HARDWARE_RESOURCE_ALLOCATION.md) — the routing decision tree.
