# 06 — HARDWARE RESOURCE ALLOCATION

The question this file answers: **for any task in this project, which device should run it, and why?**
Every recommendation below is backed by a measurement in `reports/optimization/`, not by intuition.

---

## 1. The allocation table

| Task | Device | Threads / config | Measured | Rationale |
|---|---|---|---|---|
| Download market data | CPU, network-bound | 1 | — | I/O, not compute |
| Validate data (8 checks) | CPU | 1 | <0.1 s | pure pandas |
| Align panel | CPU | 1 | <0.05 s | pure pandas |
| Build 65 features | CPU | 8 | 0.0087 s | vectorised pandas |
| HAR-RV fit + predict | CPU | 1 | 0.0043 s | 3-regressor OLS |
| GARCH(1,1) fit | CPU | 1 | 0.0402 s | serial MLE |
| EGARCH fit + 250-path sim | CPU | 1 | 0.0552 s | serial recursion |
| GJR-GARCH | CPU | 1 | ~0.04 s | same as GARCH |
| Ridge/Lasso/ElasticNet | CPU | 8 (BLAS) | <0.1 s | small dense solve |
| LightGBM (200 trees) | CPU | 8 (`n_jobs`) | 0.0643 s | histogram, memory-bound |
| Random Forest (200 trees) | CPU | **8, not −1** | ~0.2 s | see §3 |
| LSTM training | **CPU** | 8 | 11.84 s vs 10.65 s GPU | launch-bound |
| PatchTST training | **GPU** | BF16, batch 32 | 195.9 → 18.4 s (10.66×) | batched matmul |
| iTransformer training | GPU | BF16, batch 32 | 50.5 → 15.0 s (3.37×) | batched matmul |
| Any deep inference (batch ≤ 64) | CPU | 8 | — | launch overhead |
| Any deep inference (batch ≥ 256) | GPU | BF16 | — | amortised launch |
| ONNX MLP inference, batch 498 | **CPU EP** | 8 | 0.085 ms vs 1.713 ms DirectML | see [04](04_RYZEN_AI_NPU.md) |
| Rolling conformal (1 187 obs) | CPU | 1 | 0.0564 s | numpy quantiles |
| Kupiec / Christoffersen | CPU | 1 | 0.14 ms | closed-form χ² |
| Regime classification | CPU | 1 | <1 ms | two comparisons |
| Foundation-model inference | GPU if it fits, else CPU | BF16, batch 8–32 | untested | 120 M params |
| INT8 / NPU deployment | **unavailable** | — | — | Vitis AI EP absent |

---

## 2. The decision tree

```
                        ┌─────────────────────────┐
                        │ Is it training?         │
                        └───────────┬─────────────┘
                     yes            │            no
            ┌───────────────────────┴──────────────────────┐
            ▼                                              ▼
 ┌──────────────────────────┐                 ┌────────────────────────────┐
 │ Ops are sequential &     │                 │ Is the batch ≥ ~128 or the │
 │ per-step work < ~10^4 FLOP│                │ model ≥ ~1 M parameters?   │
 └───────┬──────────────────┘                 └──────────┬─────────────────┘
    yes  │            no                                yes │        no
         ▼             ▼                                   ▼         ▼
   ┌──────────┐  ┌──────────────┐                   ┌──────────┐  ┌──────────┐
   │   CPU    │  │     GPU      │                   │   GPU    │  │   CPU    │
   │ 8 threads│  │ BF16 autocast│                   │ BF16/inf │  │ 8 threads│
   │ LSTM,    │  │ PatchTST,    │                   │ large FM │  │ MLP, ONNX│
   │ GARCH,   │  │ iTransformer │                   │          │  │ EP, HAR  │
   │ LightGBM │  │              │                   │          │  │          │
   └──────────┘  └──────────────┘                   └──────────┘  └──────────┘
```

The two tests that decide everything: **sequential vs batched** (kills LSTM-on-GPU) and
**large vs small batch** (kills DirectML-on-498-rows).

---

## 3. Why the defaults in the code sometimes disagree with the table

| Code default | Table says | Action |
|---|---|---|
| `RandomForestRegressor(n_jobs=-1)` | `n_jobs=8` | change; −1 means 16 logical threads on 8 cores → slower |
| `DeepVolatilityModel(device=None)` auto-selects CUDA | LSTM should be CPU | pass `--device cpu` for LSTM, or add an architecture-aware default |
| `torch.backends.cuda.matmul.allow_tf32 = True` at import | GPU-only concern | move into `__init__` |
| `num_workers=0` in DataLoader | correct for Windows | keep |
| `ExecutionPolicy.max_cpu_threads = 8` | correct | keep |

The `device=None` case deserves a note: the auto-selector picks CUDA whenever it works, which is right
for Transformers and wrong for the LSTM. A defensible improvement is a heuristic:

```python
if self.architecture == "lstm" and len(X) < 5000:
    self.device = "cpu"          # sequential tiny ops: launch-bound
else:
    self.device = "cuda" if is_cuda_executable() else "cpu"
```

Measure before and after; the expected gain is ~10 % on the LSTM and zero risk elsewhere.

---

## 4. Concurrent execution policy

This machine has one CPU, one GPU and one NPU. Concurrency is a trap:

| Combination | Verdict |
|---|---|
| Feature build + LightGBM in parallel | ❌ both want 8 threads; the OS will oversubscribe |
| GARCH fitting (1 thread) + feature build (8) | ⚠️ possible but the GARCH fit is memory-bound too |
| Deep training on GPU + feature build on CPU | ✅ **the one genuinely useful overlap** |
| Two deep models on the GPU | ❌ 8 GB VRAM, and both slow down |
| Two deep models on the CPU | ❌ memory doubles, threads contend |
| NPU + CPU + GPU simultaneously | 📋 untestable here (no NPU path) |

`hardware/resource_manager.py` documents a sequential-by-default policy: each experiment script runs
one model at a time. Keep it. The only concurrency worth adding is a background feature build while a
long GPU job runs, and only if you have measured that neither degrades.

---

## 5. Session recipes

### 5.1 "I want all results regenerated" (~4 minutes)

```bash
python scripts/download_data.py            # ~20 s
python scripts/validate_data.py
python scripts/build_features.py
python scripts/run_baselines.py            # ~1 s
python scripts/run_ml_experiments.py       # ~1 s
python scripts/run_deep_experiments.py     # CPU ~260 s, GPU ~45 s
python scripts/run_regime_experiments.py
python scripts/run_uncertainty_experiments.py
```

Set `--device gpu` for the deep phase; everything else is CPU.

### 5.2 "I only changed a model"

Skip download/validate/features. Rerun the single phase script. The parquet splits are unchanged, so
the comparison stays valid.

### 5.3 "I am exploring an architecture"

```bash
# iterate on the GPU, keep the browser closed for RAM
python scripts/run_deep_experiments.py --device gpu
# then a final CPU run for the fair-comparison table
python scripts/run_deep_experiments.py --device cpu
```

### 5.4 "I am benchmarking hardware"

```bash
python scripts/benchmark_cpu_threading.py
python scripts/benchmark_baseline.py
python scripts/benchmark_nvidia_gpu.py
python scripts/benchmark_amd_npu.py        # DirectML — label it correctly
```

Run each three times on an idle machine and report the median; see
[10_PERFORMANCE_BENCHMARKING.md](10_PERFORMANCE_BENCHMARKING.md).

---

## 6. A worked routing example

**Task:** "Retrain the LSTM, PatchTST and iTransformer, then evaluate the best one on 1 187 test
origins."

| Step | Device | Time | Why |
|---|---|---|---|
| Load splits | CPU | 0.04 s | I/O |
| Fit LSTM (25 ep) | **CPU 8T** | 11.8 s | sequential, launch-bound |
| Fit PatchTST | **GPU BF16** | 18.4 s | batched matmul |
| Fit iTransformer | **GPU BF16** | 15.0 s | batched matmul |
| Select best on validation | CPU | <0.01 s | QLIKE comparison |
| Evaluate on 1 187 origins | CPU | <0.1 s | forward passes on 30-step windows |
| Conformal + VaR | CPU | 0.06 s | closed-form |

Total ≈ 45 s, of which the GPU contributes 33 s. Running everything on the CPU would take ≈ 260 s.
Running everything on the GPU would take ≈ 45 s but would make the LSTM 10 % slower and yield a QLIKE
that is not comparable to the CPU-benchmarked table.

**The lesson:** route by task, and record the device in every results table so the comparison stays
honest.

---

## 7. Exercises

1. **Fill in the table.** Reproduce five rows of §1 on your machine and check the numbers. Any row that
   disagrees by >20 % means the environment has drifted.
2. **Test the LSTM heuristic.** Implement the architecture-aware device default from §3 and measure the
   LSTM before/after.
3. **Concurrency.** Run feature build and a GPU training job simultaneously; measure both times vs
   sequential. Was the overlap worth it?
4. **The RF fix.** Change `n_jobs=-1` to `n_jobs=8` and time `run_ml_experiments.py`. Report the delta.
5. **Draw your own tree.** Add a branch for "batch < 8 but model > 100 M params" (foundation models) and
   justify it with a memory calculation.

---

## 8. Next

[07_GPU_OPTIMISATION.md](07_GPU_OPTIMISATION.md) — making the 10.66× larger.
