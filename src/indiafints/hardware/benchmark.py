"""Standardized performance benchmarking harness with GPU synchronization and memory telemetry."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass
class BenchmarkResult:
    name: str
    device: str
    iterations: int
    median_time_s: float
    mean_time_s: float
    min_time_s: float
    max_time_s: float
    std_time_s: float
    throughput_ops_per_s: float | None
    initial_ram_mb: float
    peak_ram_mb: float
    ram_delta_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BenchmarkHarness:
    """Rigorous benchmarking harness ensuring fair, reproducible performance metrics."""

    @staticmethod
    def _sync_device(device: str) -> None:
        """Synchronize CUDA GPU if the workload executed on CUDA."""
        if "cuda" in device.lower():
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

    @classmethod
    def run_benchmark(
        cls,
        name: str,
        func: Callable[[], Any],
        device: str = "cpu",
        warmup_runs: int = 1,
        benchmark_runs: int = 5,
        sample_count: int | None = None,
    ) -> BenchmarkResult:
        """Executes a benchmark with proper warm-up, GPU synchronization, and memory tracking."""
        proc = psutil.Process()

        # Warm-up phase
        for _ in range(warmup_runs):
            _ = func()
            cls._sync_device(device)

        ram_start = proc.memory_info().rss / (1024.0 * 1024.0)
        peak_ram = ram_start
        durations: list[float] = []

        # Benchmark repetitions
        for _ in range(benchmark_runs):
            cls._sync_device(device)
            t0 = time.perf_counter()
            _ = func()
            cls._sync_device(device)
            t1 = time.perf_counter()

            durations.append(t1 - t0)
            current_ram = proc.memory_info().rss / (1024.0 * 1024.0)
            if current_ram > peak_ram:
                peak_ram = current_ram

        ram_end = proc.memory_info().rss / (1024.0 * 1024.0)

        median_t = float(statistics.median(durations))
        mean_t = float(statistics.mean(durations))
        min_t = float(min(durations))
        max_t = float(max(durations))
        std_t = float(statistics.stdev(durations)) if len(durations) > 1 else 0.0

        throughput = None
        if sample_count is not None and median_t > 0:
            throughput = round(sample_count / median_t, 2)

        return BenchmarkResult(
            name=name,
            device=device,
            iterations=benchmark_runs,
            median_time_s=round(median_t, 6),
            mean_time_s=round(mean_t, 6),
            min_time_s=round(min_t, 6),
            max_time_s=round(max_t, 6),
            std_time_s=round(std_t, 6),
            throughput_ops_per_s=throughput,
            initial_ram_mb=round(ram_start, 2),
            peak_ram_mb=round(peak_ram, 2),
            ram_delta_mb=round(ram_end - ram_start, 2),
        )
