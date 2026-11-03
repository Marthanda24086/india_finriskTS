"""Benchmark deep sequence models (LSTM, PatchTST, iTransformer) on CPU vs NVIDIA RTX 5060 GPU.

Records training runtime, peak VRAM allocation, host RAM usage, and validation QLIKE
loss to verify numerical validity and measure the speedup delivered by sm_120 Blackwell
hardware acceleration and AMP.

Outputs:
    reports/optimization/nvidia_benchmarks.csv
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from indiafints.hardware.benchmark import BenchmarkHarness
from indiafints.hardware.resource_manager import ResourceManager
from indiafints.models.deep_models import DeepVolatilityModel, is_cuda_executable
from indiafints.models.evaluation import evaluate_forecasts


def load_dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load preprocessed features and 5-day log-RVOL target."""
    data_dir = Path("data/processed")
    train_x = pd.read_parquet(data_dir / "train_features_raw.parquet")
    train_y = pd.read_parquet(data_dir / "train_targets.parquet")["target_log_rvol_5d"]

    val_x = pd.read_parquet(data_dir / "validation_features_raw.parquet")
    val_y = pd.read_parquet(data_dir / "validation_targets.parquet")["target_log_rvol_5d"]

    val_y_var = np.exp(2.0 * val_y.values)
    return train_x, train_y, val_x, pd.Series(val_y_var, index=val_y.index)


def run_benchmarks() -> pd.DataFrame:
    # Force UTF-8 on Windows stdout/stderr to prevent cp1252 encoding crashes
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

    rm = ResourceManager()
    policy = rm.policy

    cuda_ok = is_cuda_executable()
    print("=" * 80)
    print("INDIAFINTS-RISK: NVIDIA GPU ACCELERATION BENCHMARK (RTX 5060)")
    print("=" * 80)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"CUDA Executable: {cuda_ok}")
    if cuda_ok:
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"Compute Capability: {torch.cuda.get_device_capability(0)}")
    print(f"Host CPU Policy: {policy.max_cpu_threads} threads max")
    print("-" * 80)

    train_x, train_y, val_x, val_y_var = load_dataset()
    print(f"Train Shape: {train_x.shape}, Val Shape: {val_x.shape}")
    print("-" * 80)

    architectures = ["lstm", "patchtst", "itransformer"]
    results = []

    for arch in architectures:
        print(f"\n--- Benchmarking Architecture: {arch.upper()} ---")

        # 1. CPU Run
        print(f"[{arch.upper()}] Running CPU baseline (25 epochs)...")
        cpu_model = DeepVolatilityModel(
            architecture=arch,
            epochs=25,
            batch_size=32,
            device="cpu",
            use_amp=False,
            seed=42,
        )

        cpu_preds: list[np.ndarray | None] = [None]

        def fit_predict_cpu(m=cpu_model, p=cpu_preds):
            m.fit(train_x, train_y)
            preds = m.predict(val_x)
            p[0] = preds
            return preds

        cpu_res = BenchmarkHarness.run_benchmark(
            f"{arch}_cpu",
            fit_predict_cpu,
            device="cpu",
            warmup_runs=0,
            benchmark_runs=1,
        )
        assert cpu_preds[0] is not None
        cpu_eval = evaluate_forecasts(val_y_var.values, cpu_preds[0])
        cpu_time = cpu_res.mean_time_s

        print(
            f"  CPU Time: {cpu_time:.2f}s | "
            f"RAM: {cpu_res.peak_ram_mb:.1f} MB | "
            f"Val QLIKE: {cpu_eval['qlike']:.4f}"
        )

        results.append(
            {
                "architecture": arch,
                "device": "CPU",
                "amp": False,
                "runtime_seconds": round(cpu_time, 4),
                "speedup_vs_cpu": 1.0,
                "peak_ram_mb": round(cpu_res.peak_ram_mb, 1),
                "peak_vram_mb": 0.0,
                "val_qlike": round(cpu_eval["qlike"], 4),
                "val_rmse_vol": round(cpu_eval["rmse_vol"], 4),
            }
        )

        # 2. GPU Run (if CUDA is executable)
        if cuda_ok:
            print(f"[{arch.upper()}] Running GPU + AMP (25 epochs)...")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            gpu_model = DeepVolatilityModel(
                architecture=arch,
                epochs=25,
                batch_size=32,
                device="cuda",
                use_amp=True,
                seed=42,
            )

            gpu_preds: list[np.ndarray | None] = [None]

            def fit_predict_gpu(m=gpu_model, p=gpu_preds):
                m.fit(train_x, train_y)
                preds = m.predict(val_x)
                p[0] = preds
                return preds

            gpu_res = BenchmarkHarness.run_benchmark(
                f"{arch}_gpu_amp",
                fit_predict_gpu,
                device="cuda",
                warmup_runs=0,
                benchmark_runs=1,
            )
            assert gpu_preds[0] is not None
            gpu_eval = evaluate_forecasts(val_y_var.values, gpu_preds[0])
            gpu_time = gpu_res.mean_time_s
            speedup = cpu_time / max(gpu_time, 1e-6)

            peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)

            print(
                f"  GPU Time: {gpu_time:.2f}s | "
                f"Speedup: {speedup:.2f}x | "
                f"VRAM: {peak_vram:.1f} MB | "
                f"Val QLIKE: {gpu_eval['qlike']:.4f}"
            )

            results.append(
                {
                    "architecture": arch,
                    "device": "CUDA (RTX 5060)",
                    "amp": True,
                    "runtime_seconds": round(gpu_time, 4),
                    "speedup_vs_cpu": round(speedup, 2),
                    "peak_ram_mb": round(gpu_res.peak_ram_mb, 1),
                    "peak_vram_mb": round(peak_vram, 1),
                    "val_qlike": round(gpu_eval["qlike"], 4),
                    "val_rmse_vol": round(gpu_eval["rmse_vol"], 4),
                }
            )

    df_results = pd.DataFrame(results)
    out_dir = Path("reports/optimization")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nvidia_benchmarks.csv"
    df_results.to_csv(out_path, index=False)
    print("\n" + "=" * 80)
    print(f"Benchmark results successfully saved to: {out_path}")
    print("=" * 80)
    print(df_results.to_string(index=False))
    return df_results


if __name__ == "__main__":
    run_benchmarks()
