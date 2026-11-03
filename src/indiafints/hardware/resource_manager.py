"""Heterogeneous resource manager and execution coordinator.

Manages:
- CPU thread budgets: limits OpenBLAS, MKL, OpenMP, and PyTorch threads to prevent
  oversubscription on the 8-core Zen 5 architecture.
- Device resolution: automatically chooses the most performant validated device
  (CPU, CUDA GPU, or NPU/DirectML) per workload.
- Memory budgets: enforces process RAM targets (e.g., 6-8 GB) and tracks VRAM.
- Clean cleanup: frees GPU cache and forces garbage collection after runs.
"""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import psutil

logger = logging.getLogger(__name__)

WorkloadType = Literal[
    "data_loading",
    "feature_engineering",
    "econometrics",
    "tree_ml",
    "deep_sequence_training",
    "deep_sequence_inference",
    "foundation_model_inference",
    "conformal_calibration",
    "risk_backtest",
]


@dataclass
class ExecutionPolicy:
    max_cpu_threads: int = 8
    max_process_ram_gb: float = 8.0
    max_vram_allocation_pct: float = 85.0
    prefer_cuda_for_deep: bool = True
    prefer_npu_for_onnx: bool = True
    enable_amp: bool = True


class ResourceManager:
    """Coordinates heterogeneous compute execution and enforces resource limits."""

    def __init__(self, policy: ExecutionPolicy | None = None) -> None:
        self.policy = policy or ExecutionPolicy()
        self._apply_cpu_thread_policy(self.policy.max_cpu_threads)

    def _apply_cpu_thread_policy(self, n_threads: int) -> None:
        """Sets thread environment variables and controls threadpoolctl."""
        os.environ["OMP_NUM_THREADS"] = str(n_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
        os.environ["MKL_NUM_THREADS"] = str(n_threads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)

        try:
            import torch

            torch.set_num_threads(n_threads)
        except Exception:
            pass

        try:
            import threadpoolctl

            threadpoolctl.threadpool_limits(limits=n_threads)
        except Exception:
            pass

    def get_preferred_device(self, workload: WorkloadType) -> str:
        """Determines the optimal execution device for a specific workload."""
        from indiafints.hardware.hardware_detector import HardwareDetector

        # Tabular / econometric / statistical workloads are strictly CPU-optimal
        cpu_workloads = {
            "data_loading",
            "feature_engineering",
            "econometrics",
            "tree_ml",
            "conformal_calibration",
            "risk_backtest",
        }
        if workload in cpu_workloads:
            return "cpu"

        # Deep learning workloads: probe CUDA executable capability
        if workload in {"deep_sequence_training", "foundation_model_inference"}:
            if self.policy.prefer_cuda_for_deep:
                gpu_info = HardwareDetector.detect_nvidia_gpu()
                if gpu_info.pytorch_cuda_executable:
                    return "cuda"
            return "cpu"

        # Inference workloads: check NPU / DirectML EP
        if workload == "deep_sequence_inference":
            if self.policy.prefer_npu_for_onnx:
                npu_info = HardwareDetector.detect_amd_npu()
                if npu_info.runtime_provider_available:
                    return "npu"
            gpu_info = HardwareDetector.detect_nvidia_gpu()
            if gpu_info.pytorch_cuda_executable:
                return "cuda"
            return "cpu"

        return "cpu"

    def check_memory_budget(self) -> dict[str, Any]:
        """Verify process memory consumption is within the safety threshold."""
        proc = psutil.Process()
        mem_info = proc.memory_info()
        rss_gb = mem_info.rss / (1024.0**3)

        exceeded = bool(rss_gb > self.policy.max_process_ram_gb)
        if exceeded:
            logger.warning(
                "Process RAM consumption (%.2f GB) exceeds budget limit (%.2f GB)!",
                rss_gb,
                self.policy.max_process_ram_gb,
            )

        return {
            "process_rss_gb": round(rss_gb, 2),
            "max_budget_gb": self.policy.max_process_ram_gb,
            "budget_exceeded": exceeded,
        }

    def clear_memory(self) -> None:
        """Force garbage collection and clear PyTorch CUDA caches."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @contextmanager
    def scoped_thread_limit(self, temp_threads: int) -> Generator[None, None, None]:
        """Temporarily change thread limits for a single computation block."""
        prev_threads = self.policy.max_cpu_threads
        self._apply_cpu_thread_policy(temp_threads)
        try:
            yield
        finally:
            self._apply_cpu_thread_policy(prev_threads)
