"""Monitor and runtime status checker for AMD Ryzen AI NPU."""

from __future__ import annotations

import logging
import platform
import subprocess
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class NPUMetrics:
    detected: bool
    device_name: str
    status: str
    driver_version: str
    rated_peak_tops: int
    execution_provider_active: bool
    active_provider_name: str | None
    unsupported_reasons: list[str]


class NPUMonitor:
    """Probes status of the AMD Ryzen AI XDNA Neural Processing Unit."""

    def __init__(self) -> None:
        self.device_info = self._probe_npu_device()

    def _probe_npu_device(self) -> dict[str, Any]:
        detected = False
        name = "None"
        driver = "None"
        status = "Not Detected"

        if platform.system() == "Windows":
            try:
                cmd = (
                    "Get-CimInstance Win32_PnPSignedDriver | "
                    "Where-Object { $_.DeviceName -match 'NPU|Compute Accelerator' } | "
                    "Select-Object -First 1 DeviceName, DriverVersion, Status | "
                    "ConvertTo-Json"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    import json

                    data = json.loads(res.stdout)
                    name = data.get("DeviceName", "NPU Compute Accelerator")
                    driver = data.get("DriverVersion", "Unknown")
                    status = data.get("Status", "OK")
                    detected = True
            except Exception as e:
                logger.debug("PowerShell NPU probe error: %s", e)

        return {
            "detected": detected,
            "device_name": name,
            "driver_version": driver,
            "status": status,
        }

    def sample(self) -> NPUMetrics:
        """Sample current NPU availability and runtime provider state."""
        unsupported = []
        provider_name = None
        ep_active = False

        # Check ONNX runtime
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "VitisAIExecutionProvider" in providers:
                ep_active = True
                provider_name = "VitisAIExecutionProvider"
            elif "DmlExecutionProvider" in providers or "DirectMLExecutionProvider" in providers:
                ep_active = True
                provider_name = "DmlExecutionProvider"
            else:
                unsupported.append(
                    f"ONNX Runtime installed ({ort.__version__}) but lacks VitisAI/DirectML execution provider."
                )
        except ImportError:
            unsupported.append("onnxruntime package is not installed in the current environment.")

        if not self.device_info["detected"]:
            unsupported.append(
                "AMD NPU Compute Accelerator hardware not detected in OS device tree."
            )

        return NPUMetrics(
            detected=self.device_info["detected"],
            device_name=self.device_info["device_name"],
            status=self.device_info["status"],
            driver_version=self.device_info["driver_version"],
            rated_peak_tops=50 if self.device_info["detected"] else 0,
            execution_provider_active=ep_active,
            active_provider_name=provider_name,
            unsupported_reasons=unsupported,
        )

    def get_summary(self) -> dict[str, Any]:
        """Convenience dictionary representation."""
        m = self.sample()
        return {
            "npu_detected": m.detected,
            "device_name": m.device_name,
            "status": m.status,
            "driver_version": m.driver_version,
            "rated_tops": m.rated_peak_tops,
            "ep_active": m.execution_provider_active,
            "provider_name": m.active_provider_name,
        }
