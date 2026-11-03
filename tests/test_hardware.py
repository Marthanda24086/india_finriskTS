"""Unit tests for the hardware diagnostic and resource management subsystem."""

from indiafints.hardware.benchmark import BenchmarkHarness
from indiafints.hardware.cpu_monitor import CPUMonitor
from indiafints.hardware.gpu_monitor import GPUMonitor
from indiafints.hardware.hardware_detector import HardwareDetector
from indiafints.hardware.npu_monitor import NPUMonitor
from indiafints.hardware.resource_manager import ExecutionPolicy, ResourceManager


def test_system_detection():
    sys_info = HardwareDetector.detect_system()
    assert sys_info.total_physical_ram_gb > 0, "System RAM must be positive"
    assert sys_info.available_physical_ram_gb > 0, "Available RAM must be positive"
    assert sys_info.os_architecture in ["AMD64", "x86_64", "arm64"]
    assert "Windows" in sys_info.os_name or "Linux" in sys_info.os_name


def test_cpu_detection():
    cpu_info = HardwareDetector.detect_cpu()
    assert cpu_info.physical_cores >= 1, "Must have at least 1 physical core"
    assert cpu_info.logical_threads >= cpu_info.physical_cores
    assert len(cpu_info.model) > 0


def test_gpu_detection():
    gpu_info = HardwareDetector.detect_nvidia_gpu()
    assert isinstance(gpu_info.detected, bool)
    if gpu_info.detected:
        assert gpu_info.vram_total_mib > 0
        assert "GeForce" in gpu_info.name or "RTX" in gpu_info.name or "NVIDIA" in gpu_info.name


def test_npu_detection():
    npu_info = HardwareDetector.detect_amd_npu()
    assert isinstance(npu_info.detected, bool)
    assert npu_info.architecture in ["AMD XDNA 2", "None"]


def test_hardware_detector_detect_all():
    profile = HardwareDetector.detect_all()
    d = profile.to_dict()
    assert "timestamp" in d
    assert "system" in d
    assert "cpu" in d
    assert "gpu_nvidia" in d
    assert "npu_amd" in d
    json_str = profile.to_json()
    assert len(json_str) > 100


def test_cpu_monitor():
    monitor = CPUMonitor()
    m = monitor.sample()
    assert m.process_rss_mb > 0
    assert m.system_ram_percent > 0
    assert m.process_threads >= 1

    summary = monitor.get_summary()
    assert "process_ram_rss_mb" in summary
    assert "system_ram_used_gb" in summary


def test_gpu_monitor():
    monitor = GPUMonitor()
    m = monitor.sample()
    assert isinstance(m.detected, bool)
    summary = monitor.get_summary()
    assert "gpu_detected" in summary


def test_npu_monitor():
    monitor = NPUMonitor()
    m = monitor.sample()
    assert isinstance(m.detected, bool)
    summary = monitor.get_summary()
    assert "npu_detected" in summary


def test_resource_manager():
    policy = ExecutionPolicy(max_cpu_threads=4, max_process_ram_gb=10.0)
    rm = ResourceManager(policy)

    # Preferred device routing
    assert rm.get_preferred_device("data_loading") == "cpu"
    assert rm.get_preferred_device("tree_ml") == "cpu"
    assert rm.get_preferred_device("conformal_calibration") == "cpu"
    assert rm.get_preferred_device("risk_backtest") == "cpu"

    # Memory budget check
    budget = rm.check_memory_budget()
    assert "process_rss_gb" in budget
    assert budget["budget_exceeded"] is False

    # Scoped thread limit
    with rm.scoped_thread_limit(2):
        import os

        assert os.environ.get("OMP_NUM_THREADS") == "2"
    assert os.environ.get("OMP_NUM_THREADS") == "4"


def test_benchmark_harness():
    def simple_computation():
        total = sum(i * i for i in range(10000))
        return total

    res = BenchmarkHarness.run_benchmark(
        name="test_sum",
        func=simple_computation,
        device="cpu",
        warmup_runs=1,
        benchmark_runs=3,
        sample_count=10000,
    )

    assert res.name == "test_sum"
    assert res.median_time_s > 0
    assert res.throughput_ops_per_s is not None
    assert res.throughput_ops_per_s > 0
    assert res.peak_ram_mb > 0
