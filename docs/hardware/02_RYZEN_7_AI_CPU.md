# 02 — RYZEN 7 AI CPU GUIDE

Platform: **AMD Ryzen AI 7 350 w/ Radeon 860M**, Zen 5 / Zen 5c, **8 physical cores / 16 threads**,
8 MB L2, 16 MB L3, DDR5 shared with the iGPU and NPU.

This file covers what the CPU should do in this project, how to make it fast, and how to measure that
it is fast.

---

## 1. Workload ownership

| Task | Why CPU | Measured |
|---|---|---|
| Parquet load (4 554 rows) | small, columnar, I/O-bound | 0.039 s |
| Feature build (65 features, 4 619 rows) | pandas rolling/ewm are C-level | 0.0087 s |
| HAR-RV fit + predict | 3-regressor OLS | 0.0043 s |
| GARCH(1,1)-t fit | MLE via BFGS, inherently serial | 0.0402 s |
| EGARCH fit + 250-path simulation | serial recursion | 0.0552 s |
| LightGBM 200 trees / RF 200 trees | histogram building is memory-bound | 0.0643 s |
| Rolling conformal (1 187 obs) | trivial | 0.0564 s |
| Kupiec + CC backtest | trivial | 0.14 ms |
| LSTM training | 30 sequential tiny matmuls | **11.84 s (beats GPU)** |

Everything except the Transformer models belongs on this CPU. That is not a limitation of the
hardware; it is a consequence of the workload being small and serial.

---

## 2. Thread policy — the one setting that matters

### 2.1 The measurement

| Threads | Time (s) | Speedup |
|---|---|---|
| 1 | 0.3054 | 1.00× |
| 2 | 0.1742 | 1.75× |
| 4 | 0.1266 | 2.41× |
| **8** | **0.1072** | **2.85× (best)** |
| 16 | 0.1499 | 2.04× |

Source: `reports/optimization/cpu_memory_benchmarks.csv` via `scripts/benchmark_cpu_threading.py`.

16 threads is **40 % slower than 8**. Three mechanisms:

1. **SMT contention.** Zen 5's two logical threads per core share the FP units, load/store units and L1.
   A BLAS dgemm is already saturating the FP pipeline; the sibling thread mostly steals cache.
2. **Memory bandwidth.** At 8 cores the workload is bandwidth-bound on DDR5. Two more threads per core
   add queueing delay rather than throughput.
3. **Pool oversubscription.** OpenBLAS defaults to 16 threads on this machine (probed). If
   `OMP_NUM_THREADS` is unset and two libraries each spawn 16, you get 32 threads on 16 logical CPUs.

### 2.2 The policy, as implemented

`src/indiafints/hardware/resource_manager.py`:

```python
class ExecutionPolicy:
    max_cpu_threads: int = 8

    def apply(self) -> None:
        os.environ["OMP_NUM_THREADS"]      = str(self.max_cpu_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(self.max_cpu_threads)
        os.environ["MKL_NUM_THREADS"]      = str(self.max_cpu_threads)
        os.environ["NUMEXPR_NUM_THREADS"]  = str(self.max_cpu_threads)
        torch.set_num_threads(self.max_cpu_threads)     # if torch is importable
```

**Order is not optional.** OpenBLAS reads `OPENBLAS_NUM_THREADS` **at import time**. Setting it after
`import numpy` has no effect on the already-initialised pool. Put the policy application at the top of
every entry script, before any scientific import.

Verify with:

```bash
.venv/Scripts/python -c "from threadpoolctl import threadpool_info; \
from indiafints.hardware.resource_manager import ExecutionPolicy; \
ExecutionPolicy().apply(); import numpy as np; np.dot(np.ones((500,500)),np.ones((500,500))); \
print(threadpool_info())"
```

Expect `num_threads: 8` for openblas.

### 2.3 Amdahl's law, applied

$$
S(N)=\frac{1}{s+(1-s)/N},\qquad S(8)=2.85\ \Rightarrow\ s\approx0.13 .
$$

13 % of this workload is serial — pandas index alignment, Python-level loops, file I/O. So even an
infinite-core CPU would cap at ~7.7×. **Do not chase thread counts; chase the serial fraction.**
Vectorising the remaining loops (or moving to Polars) attacks $s$, which is where the headroom is.

---

## 3. Vectorisation and memory layout

### 3.1 What the code already does well

- `rolling().sum()` / `rolling().std()` / `ewm()` instead of Python loops — these are C-level and
  cache-friendly.
- `np.log(prices / prices.shift(1))` — one vectorised pass, not a per-row loop.
- Boolean masks (`returns.where(returns < 0, 0.0) ** 2`) instead of `apply`.

### 3.2 Where the code leaves performance on the table

| Pattern | Where | Better |
|---|---|---|
| `pd.concat([df_ret, df_vol, df_cross], axis=1)` | `features/builder.py` | fine at 4 619 rows; at intraday scale, pre-allocate one DataFrame and assign columns |
| `.reindex()` then `.fillna()` on the whole frame | `data/alignment.py` | fine here; `reindex` copies |
| `df["Close"] != df["Close"].shift(1)` with `groupby().transform()` | `data/validation.py` | O(n log n) groupby for a run-length count; `np.diff` + `np.cumsum` is O(n) |
| Per-model `pd.concat([X, y], axis=1).dropna()` | every model's `fit` | recomputed for each of 6 models; cache once |

None of these matters at 4 619 rows (the whole pipeline is 9 ms). They matter if you move to intraday
data, where the same code would be 1 000× slower.

### 3.3 Polars?

`pyproject.toml` does not depend on Polars, and nothing imports it. The `learning/05` roadmap lists it
because it is worth knowing, not because this project needs it. **Do not port the pipeline to Polars
as an upgrade** — it would risk correctness for a 9 ms gain. Use it if and when the data volume grows.

---

## 4. BLAS backends

| Backend | Status here | Notes |
|---|---|---|
| **OpenBLAS 0.3.34** (via SciPy) | active | `threadpool_info()` reports it; `OPENBLAS_NUM_THREADS` governs it |
| MKL | not installed | would be faster for some dgemm shapes; not worth the dependency |
| BLIS | not installed | — |

Check which one NumPy actually linked:

```bash
.venv/Scripts/python -c "import numpy as np; np.show_config()"
```

If you ever see *two* BLAS libraries loaded (e.g. MKL from one wheel and OpenBLAS from another), you
get oversubscription and unpredictable timings. `threadpoolctl` exists to detect exactly that and is
already an optional dependency in this project.

---

## 5. CPU profiling

### 5.1 Wall-clock, per stage

```bash
.venv/Scripts/python -c "
import time, pandas as pd
from indiafints.features.builder import FeatureBuilder
t=time.perf_counter(); df=pd.read_parquet('data/interim/aligned_daily.parquet')
print('load', time.perf_counter()-t)
t=time.perf_counter()
fb=FeatureBuilder({'target':{'horizon_days':5}}); X,y=fb.build_raw_features(df)
print('features', time.perf_counter()-t, X.shape)
"
```

### 5.2 Line-level

```bash
uv pip install line_profiler
.venv/Scripts/python -m line_profiler -z scripts/build_features.py
```

### 5.3 Whole-script

```bash
.venv/Scripts/python -m cProfile -s cumulative scripts/run_baselines.py | head -30
```

Read the `cumulative` column, not `tottime`: with pandas, the time is always "inside" a library call.

### 5.4 What to expect

For `run_baselines.py`: GARCH and EGARCH fits dominate (>90 % of wall time), because `arch` uses
numerical MLE. Optimising pandas in that script would be pointless — the correct optimisation is to
cache the fitted parameters, which the project already does via `am.fix()`.

---

## 6. Memory

| Stage | Peak RSS |
|---|---|
| Parquet load (all splits) | 103 MB |
| Feature build | 133 MB |
| LSTM training (CPU) | 940 MB |
| PatchTST training (CPU) | 2.1 GB |

Against 16 GB: comfortable, with the caveat that Windows + a browser + an IDE consume 6–8 GB before
Python starts. Practical budget for Python: **~6 GB**.

Rules that keep you inside it:

- Load only the columns you need: `pd.read_parquet(path, columns=[...])`.
- Never `pd.concat` inside a loop — the quadratic copy is what actually OOMs.
- Cast feature matrices to `float32` for deep models (`SequenceDataset` already does
  `torch.tensor(X, dtype=torch.float32)`).
- Free between models: `del model; gc.collect()` after the last deep experiment.

---

## 7. CPU machine learning specifics

- **LightGBM** is already multicore; do **not** also set `OMP_NUM_THREADS=16` for it.
  `LGBMRegressor(..., n_jobs=8)` pins it to the physical core count.
- **Random Forest** in `ml_models.py` hardcodes `n_jobs=-1`, which means "all 16 logical". Given §2
  that is the wrong default here — change to `n_jobs=8` and expect a small improvement (audit notes
  this as thread contention).
- **`arch`** is single-threaded per fit. To parallelise GARCH across specifications, use
  `joblib.Parallel` at the model level, not inside `arch`.

---

## 8. Exercises

1. **Policy ordering.** Apply `ExecutionPolicy` *after* importing NumPy and re-run the thread sweep.
   Confirm the setting has no effect. Explain why in one sentence.
2. **Amdahl fit.** Using the 1-thread and 8-thread times, solve for $s$; predict the 4-thread time and
   check it against 0.1266 s.
3. **n_jobs for RF.** Change `n_jobs=-1` to `n_jobs=8`, time `run_ml_experiments.py` before and after,
   and report the change.
4. **Serial fraction hunt.** Profile `build_features.py` and identify the largest non-vectorised block.
   Vectorise it and measure.
5. **Bandwidth test.** Time a large `np.dot` (2 000×2 000) at 8 and 16 threads. Which is faster, and
   does the answer differ from the small-workload result? Explain using arithmetic intensity.

---

## 9. Next

[03_RTX_5060_CUDA.md](03_RTX_5060_CUDA.md) — the GPU, and when it is worth using.
