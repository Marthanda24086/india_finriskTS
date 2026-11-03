"""Telemetry monitor for NVIDIA Discrete GPU and VRAM allocation."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class GPUMetrics:
    detected: bool
    name: str
    utilization_percent: float | None
    vram_used_mib: float | None
    vram_total_mib: float | None
    vram_percent: float | None
    temperature_celsius: float | None
    power_watts: float | None


class GPUMonitor:
    """Non-blocking GPU telemetry sampler using nvidia-smi with torch.cuda fallback."""

    def __init__(self) -> None:
        self.available = self._probe_availability()

    def _probe_availability(self) -> bool:
        try:
            res = subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    def sample(self) -> GPUMetrics:
        """Sample GPU utilization, VRAM, temperature, and power consumption."""
        if not self.available:
            return GPUMetrics(
                detected=False,
                name="None",
                utilization_percent=None,
                vram_used_mib=None,
                vram_total_mib=None,
                vram_percent=None,
                temperature_celsius=None,
                power_watts=None,
            )

        cmd = (
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
            "--format=csv,noheader,nounits"
        )
        try:
            res = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().split("\n")[0]
                parts = [p.strip() for p in line.split(",")]
                name = parts[0]
                gpu_util = (
                    float(parts[1])
                    if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit()
                    else None
                )
                mem_used = (
                    float(parts[2])
                    if len(parts) > 2 and parts[2].replace(".", "", 1).isdigit()
                    else None
                )
                mem_total = (
                    float(parts[3])
                    if len(parts) > 3 and parts[3].replace(".", "", 1).isdigit()
                    else None
                )
                temp = (
                    float(parts[4])
                    if len(parts) > 4 and parts[4].replace(".", "", 1).isdigit()
                    else None
                )
                power = (
                    float(parts[5])
                    if len(parts) > 5 and parts[5].replace(".", "", 1).isdigit()
                    else None
                )

                vram_pct = None
                if mem_used is not None and mem_total is not None and mem_total > 0:
                    vram_pct = round((mem_used / mem_total) * 100.0, 1)

                return GPUMetrics(
                    detected=True,
                    name=name,
                    utilization_percent=gpu_util,
                    vram_used_mib=mem_used,
                    vram_total_mib=mem_total,
                    vram_percent=vram_pct,
                    temperature_celsius=temp,
                    power_watts=power,
                )
        except Exception as e:
            logger.debug("GPU telemetry sampling error: %s", e)

        # Fallback to PyTorch torch.cuda if available
        try:
            import torch

            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
                total = torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)
                return GPUMetrics(
                    detected=True,
                    name=torch.cuda.get_device_name(0),
                    utilization_percent=None,
                    vram_used_mib=round(alloc, 1),
                    vram_total_mib=round(total, 1),
                    vram_percent=round((alloc / total) * 100.0, 1),
                    temperature_celsius=None,
                    power_watts=None,
                )
        except Exception:
            pass

        return GPUMetrics(
            detected=False,
            name="None",
            utilization_percent=None,
            vram_used_mib=None,
            vram_total_mib=None,
            vram_percent=None,
            temperature_celsius=None,
            power_watts=None,
        )

    def get_summary(self) -> dict[str, Any]:
        """Convenience dictionary representation."""
        m = self.sample()
        return {
            "gpu_detected": m.detected,
            "gpu_name": m.name,
            "gpu_util_pct": m.utilization_percent,
            "vram_used_mib": m.vram_used_mib,
            "vram_pct": m.vram_percent,
            "temperature_c": m.temperature_celsius,
            "power_w": m.power_watts,
        }
