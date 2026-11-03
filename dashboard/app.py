"""Interactive Quantitative Risk & Heterogeneous Hardware Dashboard.

Provides interactive monitoring of:
1. Heterogeneous hardware telemetry (AMD Ryzen AI 7 CPU, NVIDIA RTX 5060 GPU, AMD XDNA NPU)
2. Econometric & Deep Learning model volatility forecast leaderboard
3. Conformal Prediction uncertainty intervals (Mondrian / Residual)
4. VaR / Expected Shortfall regulatory backtesting metrics
5. India VIX regime classification & real-time risk alert system
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from indiafints.hardware.cpu_monitor import CPUMonitor
from indiafints.hardware.gpu_monitor import GPUMonitor
from indiafints.hardware.npu_monitor import NPUMonitor
from indiafints.hardware.resource_manager import ResourceManager

st.set_page_config(
    page_title="IndiaFinTS-Risk Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("IndiaFinTS-Risk: Quantitative Volatility & Hardware Acceleration")
st.markdown(
    """
    **High-Performance Quantitative Financial Risk Engine** for Indian equities (NIFTY 50).
    Leveraging heterogeneous acceleration across AMD Zen 5 CPU, NVIDIA RTX 5060 (Blackwell),
    and AMD XDNA 2 NPU via DirectML.
    """
)

# Sidebar: Controls & Live Hardware Monitor
st.sidebar.header("⚡ Hardware Telemetry")

cpu_mon = CPUMonitor()
gpu_mon = GPUMonitor()
npu_mon = NPUMonitor()
rm = ResourceManager()

cpu_summary = cpu_mon.get_summary()
gpu_summary = gpu_mon.get_summary()
npu_summary = npu_mon.get_summary()
policy = rm.policy

col1, col2 = st.sidebar.columns(2)
col1.metric("CPU Util", f"{cpu_summary['cpu_percent']:.1f}%")
col2.metric("RAM Used", f"{cpu_summary['process_memory_mb']:.1f} MB")

st.sidebar.markdown(f"**CPU Policy**: `{policy.max_cpu_threads}T Physical (Zen 5)`")

st.sidebar.subheader("NVIDIA RTX 5060 GPU")
if gpu_summary["cuda_available"]:
    st.sidebar.metric("GPU Memory", f"{gpu_summary['allocated_vram_mb']:.1f} MB")
    st.sidebar.markdown(
        f"**Compute**: `{gpu_summary.get('compute_capability', '12.0')}` (Blackwell sm_120)"
    )
else:
    st.sidebar.warning("GPU Driver / PyTorch initializing")

st.sidebar.subheader("AMD XDNA 2 NPU / DirectML")
st.sidebar.markdown(f"**Status**: `{'Operational' if npu_summary['npu_detected'] else 'Inactive'}`")
st.sidebar.markdown(f"**Rated TOPS**: `{npu_summary['rated_tops']}` TOPS")
st.sidebar.markdown(
    f"**DirectML EP**: `{'Active' if npu_summary['ep_active'] else 'Not detected'}`"
)

# Tabs
tab_leaderboard, tab_benchmarks, tab_conformal, tab_var = st.tabs(
    [
        "🏆 Model Leaderboard",
        "⚡ Hardware Acceleration",
        "🎯 Conformal Uncertainty",
        "🛡️ VaR / ES Backtesting",
    ]
)

with tab_leaderboard:
    st.header("Forecasting Model Performance Leaderboard")
    st.markdown(
        "Out-of-sample performance on Validation & Test periods evaluated under **QLIKE loss** (strictly robust)."
    )

    # Load baseline benchmarks if available
    baseline_path = Path("reports/optimization/baseline_benchmarks.csv")
    if baseline_path.exists():
        df_base = pd.read_csv(baseline_path)
        st.dataframe(df_base, use_container_width=True)
    else:
        st.info("Baseline benchmarks CSV not found.")

with tab_benchmarks:
    st.header("Hardware Acceleration & Benchmarks")

    col_bench1, col_bench2 = st.columns(2)

    with col_bench1:
        st.subheader("CPU Thread Scalability (AMD Ryzen AI 7)")
        cpu_bench_path = Path("reports/optimization/cpu_memory_benchmarks.csv")
        if cpu_bench_path.exists():
            df_cpu = pd.read_csv(cpu_bench_path)
            st.dataframe(df_cpu, use_container_width=True)
            st.caption("Empirical optimum is 8 threads (2.85x speedup over single-threaded).")

    with col_bench2:
        st.subheader("AMD NPU / DirectML Feasibility")
        npu_bench_path = Path("reports/optimization/amd_npu_benchmarks.csv")
        if npu_bench_path.exists():
            df_npu = pd.read_csv(npu_bench_path)
            st.dataframe(df_npu, use_container_width=True)
            st.caption(
                "DirectML enables ultra-low latency edge scoring without waking discrete GPU."
            )

with tab_conformal:
    st.header("Conformal Risk Intervals (Distribution-Free)")
    st.markdown(
        """
        Conformal prediction guarantees finite-sample coverage $1 - \\alpha$ without Gaussian
        distributional assumptions. Intervals adapt dynamically to volatility spikes and market turbulence.
        """
    )
    fig_conformal = Path("reports/figures/conformal_prediction_intervals.png")
    if fig_conformal.exists():
        st.image(str(fig_conformal), caption="Conformal Prediction Bounds (90% & 95%) on NIFTY 50")
    else:
        st.info("Conformal intervals figure found in reports/figures/")

with tab_var:
    st.header("Value-at-Risk (VaR) & Expected Shortfall (ES)")
    st.markdown(
        """
        Regulatory risk backtesting across 1% and 5% VaR levels. Evaluated using Kupiec POF
        and Christoffersen independence tests to ensure unconditional and conditional coverage.
        """
    )
    fig_var = Path("reports/figures/var_backtest_exceedances.png")
    if fig_var.exists():
        st.image(str(fig_var), caption="VaR 99% and 95% Historical Exceedances")
    else:
        st.info("VaR backtest figure found in reports/figures/")
