"""Hardware diagnostics, monitoring, and heterogeneous resource management subsystem.

Exposes:
- HardwareDetector: Programmatic discovery of CPU, GPU, NPU, and memory.
- CPUMonitor, GPUMonitor, NPUMonitor: Telemetry sampling.
- ResourceManager: Heterogeneous execution coordinator and memory manager.
- BenchmarkHarness: Standardized timing and throughput benchmarking.
"""

from indiafints.hardware.benchmark import BenchmarkHarness, BenchmarkResult
from indiafints.hardware.cpu_monitor import CPUMonitor
from indiafints.hardware.gpu_monitor import GPUMonitor
from indiafints.hardware.hardware_detector import HardwareDetector, HardwareProfile
from indiafints.hardware.npu_monitor import NPUMonitor
from indiafints.hardware.resource_manager import ExecutionPolicy, ResourceManager

__all__ = [
    "HardwareDetector",
    "HardwareProfile",
    "CPUMonitor",
    "GPUMonitor",
    "NPUMonitor",
    "ResourceManager",
    "ExecutionPolicy",
    "BenchmarkHarness",
    "BenchmarkResult",
]
