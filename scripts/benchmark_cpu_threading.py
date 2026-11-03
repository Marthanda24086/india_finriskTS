"""CPU thread scalability and memory benchmarking script.

Tests representative numerical and ML workloads across thread allocations:
- 1 thread (single-threaded baseline)
- 4 threads (half physical cores)
- 8 threads (exact physical core count of AMD Ryzen AI 7 350)
- 16 threads (all logical threads / hyperthreads)

Outputs:
- reports/optimization/cpu_memory_benchmarks.csv
"""

from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT_CSV = ROOT / "reports" / "optimization" / "cpu_memory_benchmarks.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

from indiafints.hardware.resource_manager import ExecutionPolicy, ResourceManager  # noqa: E402


def run_workload_suite(
    n_threads: int, X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame
) -> dict[str, float]:
    """Runs a fixed set of CPU workloads under a specific thread limit."""
    _ = ResourceManager(ExecutionPolicy(max_cpu_threads=n_threads))

    # 1. NumPy Matrix Multiplication (OpenBLAS)
    np_mat = np.random.randn(1500, 1500).astype(np.float64)
    # Warmup
    _ = np_mat @ np_mat
    t0 = time.perf_counter()
    for _ in range(3):
        _ = np_mat @ np_mat
    t_matmul = (time.perf_counter() - t0) / 3.0

    # 2. LightGBM Model Training (OpenMP)
    model = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        n_jobs=n_threads,
        random_state=42,
        verbosity=-1,
    )
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    _ = model.predict(X_te)
    t_lgb = time.perf_counter() - t0

    # 3. GARCH Estimation (scipy optimization)
    from indiafints.models.garch import GarchBaselineModel

    garch = GarchBaselineModel(model_type="GARCH", dist="StudentsT", horizon=5)
    t0 = time.perf_counter()
    garch.fit(X_tr["ret_lag0"])
    t_garch = time.perf_counter() - t0

    return {
        "threads": n_threads,
        "matmul_time_s": round(t_matmul, 4),
        "lightgbm_time_s": round(t_lgb, 4),
        "garch_time_s": round(t_garch, 4),
        "total_time_s": round(t_matmul + t_lgb + t_garch, 4),
        "process_ram_mb": round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1),
    }


def main() -> None:
    print("=" * 70)
    print("INDIAFINTS-RISK: CPU THREADING & SCALABILITY BENCHMARK")
    print("=" * 70)

    # Load data
    X_train = pd.read_parquet(PROC / "train_features_raw.parquet")
    y_train = pd.read_parquet(PROC / "train_targets.parquet")
    X_test = pd.read_parquet(PROC / "test_features_raw.parquet")

    clean_mask = X_train.notna().all(axis=1) & y_train["target_log_rvol_5d"].notna()
    X_tr_c = X_train[clean_mask]
    y_tr_c = y_train["target_log_rvol_5d"][clean_mask]

    thread_configs = [1, 2, 4, 8, 16]
    results = []

    for t in thread_configs:
        print(f"\nEvaluating with {t:2d} threads...")
        res = run_workload_suite(t, X_tr_c, y_tr_c, X_test)
        print(
            f"  MatMul: {res['matmul_time_s']:6.4f}s | "
            f"LightGBM: {res['lightgbm_time_s']:6.4f}s | "
            f"GARCH: {res['garch_time_s']:6.4f}s | "
            f"Total: {res['total_time_s']:6.4f}s"
        )
        results.append(res)

    # Write results to CSV
    keys = [
        "threads",
        "matmul_time_s",
        "lightgbm_time_s",
        "garch_time_s",
        "total_time_s",
        "process_ram_mb",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print(f"✓ CPU & Memory benchmarks saved to: {OUT_CSV}")
    print("=" * 70)

    # Calculate speedups
    baseline = results[0]["total_time_s"]
    best = min(results, key=lambda x: x["total_time_s"])
    print(f"\nSingle-threaded Total:  {baseline:.4f}s")
    print(f"Optimal Thread Count:   {best['threads']} threads ({best['total_time_s']:.4f}s)")
    print(f"Measured Speedup:       {baseline / best['total_time_s']:.2f}×")


if __name__ == "__main__":
    main()
