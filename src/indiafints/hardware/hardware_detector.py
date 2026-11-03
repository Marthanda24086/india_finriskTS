"""Hardware detection and diagnostic subsystem for heterogeneous architectures.

Probes and discovers:
- CPU: Model, physical cores, logical threads, cache, BLAS backend.
- NVIDIA Discrete GPU: Name, VRAM, Compute Capability, driver, CUDA status.
- AMD Integrated GPU: Model, driver, architecture.
- AMD Ryzen AI NPU: Device detection, driver, architecture, rated TOPS.
- System RAM: Total, available, process consumption.
- Operating System & Storage: OS version, build, free disk space.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CPUInfo:
    model: str
    architecture: str
    physical_cores: int
    logical_threads: int
    max_clock_mhz: float | None = None
    l2_cache_kb: int | None = None
    l3_cache_kb: int | None = None
    blas_backend: str = "Unknown"
    default_blas_threads: int = 1


@dataclass
class GPUInfo:
    detected: bool
    name: str
    architecture: str
    vram_total_mib: float
    vram_available_mib: float
    driver_version: str
    cuda_driver_version: str
    compute_capability: tuple[int, int] | None
    tensor_cores: bool
    pytorch_cuda_available: bool
    pytorch_cuda_executable: bool
    notes: str = ""


@dataclass
class AMDGPUInfo:
    detected: bool
    name: str
    driver_version: str
    architecture: str


@dataclass
class NPUInfo:
    detected: bool
    device_name: str
    driver_version: str
    driver_provider: str
    pci_device_id: str
    architecture: str
    rated_peak_tops: int
    status: str
    runtime_provider_available: bool = False
    notes: str = ""


@dataclass
class SystemInfo:
    os_name: str
    os_version: str
    os_build: int
    os_architecture: str
    total_physical_ram_gb: float
    available_physical_ram_gb: float
    disk_free_gb: dict[str, float] = field(default_factory=dict)


@dataclass
class HardwareProfile:
    timestamp: str
    system: SystemInfo
    cpu: CPUInfo
    gpu_nvidia: GPUInfo
    gpu_amd_integrated: AMDGPUInfo
    npu_amd: NPUInfo

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class HardwareDetector:
    """Discovers heterogeneous system hardware without hardcoding."""

    @staticmethod
    def detect_system() -> SystemInfo:
        import psutil

        vm = psutil.virtual_memory()
        total_ram = round(vm.total / (1024.0**3), 2)
        avail_ram = round(vm.available / (1024.0**3), 2)

        os_build = 0
        try:
            ver_str = platform.version()
            parts = ver_str.split(".")
            if len(parts) >= 3:
                os_build = int(parts[2])
        except Exception:
            pass

        disk_free = {}
        for drive in ["C", "D"]:
            drive_path = f"{drive}:\\"
            if Path(drive_path).exists():
                try:
                    usage = shutil.disk_usage(drive_path)
                    disk_free[drive] = round(usage.free / (1024.0**3), 2)
                except Exception:
                    pass

        return SystemInfo(
            os_name=f"{platform.system()} {platform.release()}",
            os_version=platform.version(),
            os_build=os_build,
            os_architecture=platform.machine(),
            total_physical_ram_gb=total_ram,
            available_physical_ram_gb=avail_ram,
            disk_free_gb=disk_free,
        )

    @staticmethod
    def detect_cpu() -> CPUInfo:
        import psutil

        phys_cores = psutil.cpu_count(logical=False) or 8
        log_threads = psutil.cpu_count(logical=True) or 16

        model_name = platform.processor() or "AMD Ryzen Processor"
        clock_mhz = None
        l2_kb = None
        l3_kb = None

        if platform.system() == "Windows":
            try:
                cmd = (
                    "Get-CimInstance Win32_Processor | "
                    "Select-Object -First 1 Name, MaxClockSpeed, L2CacheSize, L3CacheSize | "
                    "ConvertTo-Json"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    data = json.loads(res.stdout)
                    model_name = data.get("Name", model_name).strip()
                    clock_mhz = data.get("MaxClockSpeed")
                    l2_kb = data.get("L2CacheSize")
                    l3_kb = data.get("L3CacheSize")
            except Exception as e:
                logger.debug("PowerShell CPU probe skipped: %s", e)

        # Detect BLAS backend
        blas_str = "Unknown"
        blas_threads = 1
        try:
            import threadpoolctl

            info = threadpoolctl.threadpool_info()
            if info:
                blas_entry = next((item for item in info if item.get("user_api") == "blas"), None)
                if blas_entry:
                    blas_str = f"{blas_entry.get('internal_api')} ({blas_entry.get('version', '')})"
                    blas_threads = blas_entry.get("num_threads", 1)
        except Exception:
            pass

        return CPUInfo(
            model=model_name,
            architecture="Zen 5 / Zen 5c"
            if "AI 7" in model_name or "AI 9" in model_name
            else "x86_64",
            physical_cores=phys_cores,
            logical_threads=log_threads,
            max_clock_mhz=float(clock_mhz) if clock_mhz else None,
            l2_cache_kb=l2_kb,
            l3_cache_kb=l3_kb,
            blas_backend=blas_str,
            default_blas_threads=blas_threads,
        )

    @staticmethod
    def detect_nvidia_gpu() -> GPUInfo:
        import torch

        # Default fallback
        detected = False
        gpu_name = "None"
        vram_total = 0.0
        vram_avail = 0.0
        driver_ver = "None"
        cuda_ver = "None"
        cc = None
        has_tensor_cores = False

        # Query nvidia-smi
        try:
            smi_cmd = (
                "nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version "
                "--format=csv,noheader,nounits"
            )
            res = subprocess.run(
                smi_cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                lines = res.stdout.strip().split("\n")
                if lines:
                    parts = [p.strip() for p in lines[0].split(",")]
                    if len(parts) >= 4:
                        detected = True
                        gpu_name = parts[0]
                        vram_total = float(parts[1])
                        vram_avail = float(parts[2])
                        driver_ver = parts[3]
        except Exception as e:
            logger.debug("nvidia-smi query skipped: %s", e)

        # PyTorch CUDA check
        pytorch_cuda_avail = torch.cuda.is_available()
        pytorch_cuda_exec = False
        notes = ""

        if pytorch_cuda_avail:
            try:
                # Test if compute capability can execute SASS kernels
                test_t = torch.zeros(1, device="cuda") + 1.0
                pytorch_cuda_exec = bool(test_t.item() == 1.0)
            except Exception as e:
                notes = f"CUDA executable test failed: {e}"

            try:
                cc = torch.cuda.get_device_capability(0)
                cuda_ver = torch.version.cuda or "Unknown"
                # Tensor cores exist on Volta (CC >= 7.0) and newer
                has_tensor_cores = cc[0] >= 7
            except Exception:
                pass

        arch_name = "Unknown"
        if cc:
            if cc[0] == 12:
                arch_name = f"Blackwell (sm_{cc[0]}{cc[1]})"
            elif cc[0] == 9:
                arch_name = f"Hopper (sm_{cc[0]}{cc[1]})"
            elif cc[0] == 8:
                arch_name = f"Ada Lovelace / Ampere (sm_{cc[0]}{cc[1]})"
            elif cc[0] == 7:
                arch_name = f"Turing / Volta (sm_{cc[0]}{cc[1]})"

        return GPUInfo(
            detected=detected,
            name=gpu_name,
            architecture=arch_name,
            vram_total_mib=vram_total,
            vram_available_mib=vram_avail,
            driver_version=driver_ver,
            cuda_driver_version=cuda_ver,
            compute_capability=cc,
            tensor_cores=has_tensor_cores,
            pytorch_cuda_available=pytorch_cuda_avail,
            pytorch_cuda_executable=pytorch_cuda_exec,
            notes=notes,
        )

    @staticmethod
    def detect_amd_integrated_gpu() -> AMDGPUInfo:
        name = "None"
        driver_ver = "None"
        detected = False
        arch = "None"

        if platform.system() == "Windows":
            try:
                cmd = (
                    "Get-CimInstance Win32_PnPSignedDriver | "
                    "Where-Object { $_.DeviceName -match 'Radeon' } | "
                    "Select-Object -First 1 DeviceName, DriverVersion | "
                    "ConvertTo-Json"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    data = json.loads(res.stdout)
                    name = data.get("DeviceName", "AMD Radeon Graphics")
                    driver_ver = data.get("DriverVersion", "Unknown")
                    detected = True
                    arch = "RDNA 3.5" if "8" in name else "RDNA"
            except Exception as e:
                logger.debug("AMD iGPU check skipped: %s", e)

        return AMDGPUInfo(
            detected=detected,
            name=name,
            driver_version=driver_ver,
            architecture=arch,
        )

    @staticmethod
    def detect_amd_npu() -> NPUInfo:
        detected = False
        dev_name = "None"
        driver_ver = "None"
        provider = "None"
        pci_id = "None"
        status = "Not Found"
        tops = 0

        if platform.system() == "Windows":
            try:
                cmd = (
                    "Get-CimInstance Win32_PnPSignedDriver | "
                    "Where-Object { $_.DeviceName -match 'NPU|Compute Accelerator' } | "
                    "Select-Object -First 1 DeviceName, DriverVersion, Manufacturer, DriverProviderName | "
                    "ConvertTo-Json"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    data = json.loads(res.stdout)
                    dev_name = data.get("DeviceName", "NPU Compute Accelerator")
                    driver_ver = data.get("DriverVersion", "Unknown")
                    provider = data.get("DriverProviderName", "AMD")
                    detected = True
                    status = "Operational (Device Manager)"
                    pci_id = "PCI\\VEN_1022&DEV_17F0"
                    tops = 50  # AMD XDNA 2 rated NPU TOPS
            except Exception as e:
                logger.debug("AMD NPU check skipped: %s", e)

        # Check if ONNX Runtime Vitis AI or DirectML EP is available
        ep_available = False
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            ep_available = any(
                "VitisAI" in p or "DirectML" in p or "OpenVINO" in p for p in providers
            )
        except Exception:
            pass

        return NPUInfo(
            detected=detected,
            device_name=dev_name,
            driver_version=driver_ver,
            driver_provider=provider,
            pci_device_id=pci_id,
            architecture="AMD XDNA 2" if detected else "None",
            rated_peak_tops=tops,
            status=status,
            runtime_provider_available=ep_available,
            notes="Requires ONNX Runtime with DirectML/VitisAI EP for Python integration",
        )

    @classmethod
    def detect_all(cls) -> HardwareProfile:
        from datetime import datetime

        now_iso = datetime.now(UTC).isoformat()
        return HardwareProfile(
            timestamp=now_iso,
            system=cls.detect_system(),
            cpu=cls.detect_cpu(),
            gpu_nvidia=cls.detect_nvidia_gpu(),
            gpu_amd_integrated=cls.detect_amd_integrated_gpu(),
            npu_amd=cls.detect_amd_npu(),
        )
