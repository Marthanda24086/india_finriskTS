"""Low-overhead CPU and system RAM telemetry monitor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass
class CPUMetrics:
    overall_percent: float
    per_core_percent: list[float]
    process_rss_mb: float
    process_vms_mb: float
    process_threads: int
    system_ram_used_gb: float
    system_ram_available_gb: float
    system_ram_percent: float


class CPUMonitor:
    """Non-blocking, minimal overhead monitor for CPU and process RAM."""

    def __init__(self) -> None:
        self.process = psutil.Process(os.getpid())
        # First call to cpu_percent initializes tracking
        _ = psutil.cpu_percent(interval=None)

    def sample(self) -> CPUMetrics:
        """Sample current CPU and RAM metrics without blocking."""
        vm = psutil.virtual_memory()
        mem_info = self.process.memory_info()

        overall_cpu = psutil.cpu_percent(interval=None)
        per_core = psutil.cpu_percent(interval=None, percpu=True)

        return CPUMetrics(
            overall_percent=float(overall_cpu),
            per_core_percent=[float(x) for x in per_core],
            process_rss_mb=round(mem_info.rss / (1024.0 * 1024.0), 2),
            process_vms_mb=round(mem_info.vms / (1024.0 * 1024.0), 2),
            process_threads=self.process.num_threads(),
            system_ram_used_gb=round((vm.total - vm.available) / (1024.0**3), 2),
            system_ram_available_gb=round(vm.available / (1024.0**3), 2),
            system_ram_percent=float(vm.percent),
        )

    def get_summary(self) -> dict[str, Any]:
        """Convenience dictionary representation."""
        m = self.sample()
        return {
            "cpu_percent": m.overall_percent,
            "process_ram_rss_mb": m.process_rss_mb,
            "system_ram_used_gb": m.system_ram_used_gb,
            "system_ram_percent": m.system_ram_percent,
            "threads": m.process_threads,
        }
