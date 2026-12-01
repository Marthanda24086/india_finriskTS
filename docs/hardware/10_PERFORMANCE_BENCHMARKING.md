# 10 — PERFORMANCE BENCHMARKING

The purpose of this file is to make CPU/GPU/NPU comparisons defensible. Most published "N× speedup"
claims fail on at least three of the six rules below.

---

## 1. The six rules

| # | Rule | Why | Implemented in |
|---|---|---|---|
| 1 | **Warm up** ≥3 iterations | first call allocates, JITs, loads kernels | `hardware/benchmark.py` |
| 2 | **Synchronise** the GPU before timing | CUDA is async; otherwise you time launch | `hardware/benchmark.py` |
| 3 | **Repeat** ≥5 runs, report median + IQR | single runs are noise, especially on WDDM | partially |
| 4 | **Hold the workload constant** | same batch, epochs, seed, data | project convention |
| 5 | **Report peak memory**, not just time | a speedup that OOMs is not a speedup | `hardware/benchmark.py` |
| 6 | **Check numerical equivalence** | faster + wrong is not faster | benchmarks + Phase 7 |

The project implements 1, 2, 5 and (for the MLP) 6. Rules 3 and 4 are honoured in the *comparison
tables* but not enforced by the harness.

---

## 2. Metrics, defined precisely

| Metric | Definition | Where used |
|---|---|---|
| **Wall-clock time** | `perf_counter` delta around the whole job | training benchmarks |
| **Latency** | time for one forward pass, batch = 1 | live inference |
| **Throughput** | samples / second at a given batch | ONNX comparisons |
| **Cold start** | first invocation incl. context creation | deployment |
| **Warm inference** | steady-state latency after warm-up | deployment |
| **Peak RSS** | `psutil` `rss` max | CPU runs |
| **Peak VRAM** | `torch.cuda.max_memory_allocated()` and `nvidia-smi` | GPU runs |
| **Utilisation** | `nvidia-smi utilization.gpu` | GPU runs |
| **Power** | `nvidia-smi power.draw` | thermal analysis |
| **Numerical equivalence** | max/mean abs diff, p99, downstream metric delta | every accelerated path |

**Cold start matters more than people expect.** A CUDA context is 300–600 MB and 1–3 s; an ONNX session
with DirectML is slower still. A live daily predictor pays it every invocation; a batch job pays it once.

---

## 3. The harness

`src/indiafints/hardware/benchmark.py` provides the timing primitive:

```python
from indiafints.hardware.benchmark import benchmark_callable
stats = benchmark_callable(fn, warmup=3, repeats=5, sync_cuda=True)
# -> {"median_ms", "mean_ms", "min_ms", "max_ms", ...}
```

and `reset_cuda_peak()` / `peak_vram_mib()` for memory. Use it rather than writing a new timer, so all
numbers in `reports/optimization/` are produced identically.

---

## 4. Timing code that is actually correct

```python
import statistics, time, torch

def time_it(fn, warmup=3, reps=5, cuda=False):
    for _ in range(warmup):
        fn()
    if cuda: torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        if cuda: torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda: torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)

    times.sort()
    return {"median_ms": statistics.median(times),
            "iqr_ms": times[int(0.75*len(times))-1] - times[int(0.25*len(times))-1],
            "min_ms": times[0], "max_ms": times[-1]}
```

Three details that are easy to get wrong:
- `synchronize()` **before** `t0` as well as after, or the previous iteration's tail leaks into this one.
- `perf_counter`, not `time.time` (the latter has ~15 ms granularity on Windows).
- Report the IQR: on a laptop, a 10 % spread between runs is normal and a single number hides it.

---

## 5. Comparing CPU, GPU and NPU fairly

A fair comparison has **five** matching conditions:

| Condition | Why |
|---|---|
| Same data, same 498/1 187 rows | different data = different work |
| Same batch size | throughput is batch-dependent |
| Same numeric precision *or* an explicit note | FP32 CPU vs INT8 NPU is not a like-for-like comparison |
| Same warm-up policy | cold start vs steady state |
| Same accuracy check | a faster path with worse QLIKE is a different model |

The project's existing comparison violates one of these implicitly: DirectML at FP32 was compared with
the CPU EP at FP32 (fair), but **the NPU path does not exist**, so the table is missing its fourth row
(audit F14). State that rather than filling it.

### 5.1 The table to publish

| Target | Precision | Batch | Median latency | IQR | Peak mem | QLIKE | ΔQLIKE |
|---|---|---|---|---|---|---|---|
| PyTorch CPU (8T) | FP32 | 498 | — | — | 133 MB | −6.2746 | 0 |
| ONNX CPU EP | FP32 | 498 | 0.085 ms | — | — | −6.2746 | 0 |
| ONNX DirectML | FP32 | 498 | 1.713 ms | — | — | −6.2746 | 0 |
| ONNX NPU | INT8 | 498 | **blocked** | — | — | — | — |

---

## 6. What the project's numbers show

| Workload | Device | Time | Ratio | Interpretation |
|---|---|---|---|---|
| Parquet load | CPU | 0.0389 s | — | I/O |
| Feature build | CPU | 0.0087 s | — | vectorised pandas |
| HAR-RV | CPU | 0.0043 s | — | OLS |
| GARCH(1,1)-t | CPU | 0.0402 s | — | MLE dominates econometrics |
| EGARCH + sim | CPU | 0.0552 s | — | 250 paths |
| LightGBM | CPU | 0.0643 s | — | histogram |
| LSTM 25 ep | CPU 8T | 11.84 s | 1.00× | baseline |
| LSTM 25 ep | RTX 5060 BF16 | 10.65 s | **0.91×** | GPU *slower* — launch-bound |
| PatchTST 25 ep | CPU 8T | 195.93 s | 1.00× | |
| PatchTST 25 ep | RTX 5060 BF16 | 18.38 s | **10.66×** | batched matmul |
| iTransformer 25 ep | CPU 8T | 50.51 s | 1.00× | |
| iTransformer 25 ep | RTX 5060 BF16 | 14.97 s | **3.37×** | |
| Rolling conformal | CPU | 0.0564 s | — | numpy |
| Kupiec + CC | CPU | 0.14 ms | — | closed form |
| CPU 1 thread | | 0.3054 s | 1.00× | |
| CPU 8 threads | | 0.1072 s | **2.85×** | best |
| CPU 16 threads | | 0.1499 s | 2.04× | 40 % slower than 8 |

The two most valuable rows are the ones that *didn't* improve: LSTM at 0.91× and 16 threads at 2.04×.
Reporting negative results from an optimisation campaign is what separates a measurement from a
marketing claim.

---

## 7. Statistical honesty

At $n=5$ repetitions the median is stable but the IQR is not. Two recommendations:

- For a headline speedup, run 10 repetitions and report median plus a bootstrap CI on the median.
- For a comparison table, report the **ratio of medians**, and if the two IQRs overlap, say the
  difference is not resolvable.

A concrete example of where this matters: the LSTM's 11.84 s vs 10.65 s is a 10 % difference with
run-to-run noise of a similar magnitude on a laptop GPU. The defensible statement is *"the GPU provides
no material benefit for the LSTM at this size"*, not *"the GPU is 1.1× faster"*.

---

## 8. Power and thermal measurement

```bash
nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu \
           --format=csv -l 1
```

For a laptop, sustained runs throttle. Two protocols:

1. **Short benchmark** (what this project reports): 15–60 s runs. Clocks stay boosted. Numbers are
   optimistic.
2. **Sustained benchmark**: 10+ minutes, report the steady-state throughput after clocks settle.

State which one you used. If you claim "10.66×", a reader will assume sustained; measure it that way
before publishing.

---

## 9. Recording a benchmark

Every benchmark run should leave a record containing:

```json
{
  "timestamp": "...", "git_commit": "...", "git_dirty": false,
  "cpu": "AMD Ryzen AI 7 350", "threads": 8,
  "gpu": "RTX 5060 Laptop", "compute_capability": [12,0],
  "torch": "2.14.1+cu130", "cuda": "13.0",
  "workload": "patchtst_25ep_batch32",
  "device": "cuda", "dtype": "bfloat16",
  "median_ms": 18380, "iqr_ms": 1200, "peak_vram_mib": 242,
  "val_qlike": -6.1456
}
```

`reports/optimization/hardware_report.json` is close to this but is missing `git_commit`, `iqr` and
`val_qlike`, and contains typed values (audit F13). Treat it as a starting point, not a template.

---

## 10. Exercises

1. **Reproduce §6.** Run the four benchmark scripts and rebuild the table. Which rows disagree by more
   than 20 %?
2. **IQR.** Modify `benchmark_callable` to return IQR and re-run the LSTM comparison. Do the CPU and GPU
   medians overlap?
3. **Cold vs warm.** Time the first ONNX session creation and the first inference separately from the
   steady state. Report all three.
4. **Sustained vs burst.** Run PatchTST for 10 minutes straight, logging power and clocks. What is the
   steady-state speedup vs the 18.38 s short-run figure?
5. **Fairness audit.** Add an "NPU" row to the §5.1 table with the value `blocked`, and a footnote
   explaining exactly why. That footnote is the deliverable.

---

## 11. References

- Hoefler, T. & Belli, R. (2015). Scientific Benchmarking of Parallel Computing Systems. SC'15.
- Georges, A., Buytaert, D. & Eeckhout, L. (2007). Statistically Rigorous Java Performance Evaluation.
  OOPSLA.
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD. (Benchmarking
  methodology in §4.)
- PyTorch (2026). *Benchmarking*: <https://pytorch.org/docs/stable/benchmark_utils.html>
- NVIDIA (2026). *nvidia-smi* docs: <https://docs.nvidia.com/deploy/nvidia-smi/>

---

## 12. Where to go next

Hardware handbook complete. Continue with the research handbook:
[../research/01_RESEARCH_OBJECTIVES.md](../research/01_RESEARCH_OBJECTIVES.md).
