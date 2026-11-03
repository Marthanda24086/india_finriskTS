"""Benchmark baseline execution times and memory usage of the existing IndiaFinTS-Risk system.

Measures:
1. Data Loading (Parquet IO)
2. Feature Generation (65 features on 4,619 daily rows)
3. HAR-RV Baseline (Fit + 5-day Predict)
4. GARCH(1,1)-t Baseline (Fit + 5-day Simulation/Predict)
5. EGARCH(1,1)-t Baseline (Fit + 5-day Simulation/Predict)
6. LightGBM Tree Model (Fit + Predict on 65 features)
7. LSTM Deep Model (Fit 25 epochs + Predict)
8. Rolling Conformal Prediction (W=252 on 1,187 test days)
9. VaR/ES Backtesting (Kupiec + Christoffersen tests)

Outputs:
- reports/optimization/baseline_benchmarks.csv
"""

from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
OUT_CSV = ROOT / "reports" / "optimization" / "baseline_benchmarks.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def get_process_ram_mb() -> float:
    """Returns current process Working Set (RSS) RAM in megabytes."""
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def main() -> None:
    print("=" * 70)
    print("INDIAFINTS-RISK: BASELINE PERFORMANCE BENCHMARKING")
    print("=" * 70)

    benchmarks = []

    # 1. Data Loading Benchmark
    print("\n[1/9] Benchmarking Data Loading (Parquet IO)...")
    t0 = time.perf_counter()
    ram0 = get_process_ram_mb()
    X_train = pd.read_parquet(PROC / "train_features_raw.parquet")
    y_train = pd.read_parquet(PROC / "train_targets.parquet")
    X_val = pd.read_parquet(PROC / "validation_features_raw.parquet")
    y_val = pd.read_parquet(PROC / "validation_targets.parquet")
    X_test = pd.read_parquet(PROC / "test_features_raw.parquet")
    y_test = pd.read_parquet(PROC / "test_targets.parquet")
    t1 = time.perf_counter()
    ram1 = get_process_ram_mb()
    load_time = t1 - t0
    print(f"  Duration: {load_time:.4f}s | RAM: {ram1:.1f} MB (+{ram1 - ram0:.1f} MB)")
    benchmarks.append(
        {
            "Component": "Data Loading (Train+Val+Test Parquet)",
            "Device": "CPU",
            "Samples": len(X_train) + len(X_val) + len(X_test),
            "Duration_s": round(load_time, 4),
            "RAM_MB": round(ram1, 1),
            "Throughput_ops_per_s": round((len(X_train) + len(X_val) + len(X_test)) / load_time, 1),
        }
    )

    # 2. Feature Generation Benchmark
    print("\n[2/9] Benchmarking Feature Generation (65 features on aligned data)...")
    import yaml

    from indiafints.features.builder import FeatureBuilder

    with open(ROOT / "configs" / "features.yaml") as f:
        feat_cfg = yaml.safe_load(f)
    aligned_df = pd.read_parquet(INTERIM / "aligned_daily.parquet")

    t0 = time.perf_counter()
    builder = FeatureBuilder(config=feat_cfg)
    feats, targets = builder.build_raw_features(aligned_df)
    t1 = time.perf_counter()
    feat_time = t1 - t0
    print(f"  Duration: {feat_time:.4f}s | Rows: {len(feats)} | Cols: {feats.shape[1]}")
    benchmarks.append(
        {
            "Component": "Feature Generation (65 feats)",
            "Device": "CPU",
            "Samples": len(feats),
            "Duration_s": round(feat_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(feats) / feat_time, 1),
        }
    )

    # 3. HAR-RV Baseline Benchmark
    print("\n[3/9] Benchmarking HAR-RV Baseline (Fit + 5-day Predict)...")
    from indiafints.models.har import HarRvModel

    har = HarRvModel(mode="variance")
    t0 = time.perf_counter()
    har.fit(X_train, y_train["target_rv_5d"])
    har_preds = har.predict(X_test)
    t1 = time.perf_counter()
    har_time = t1 - t0
    print(f"  Duration: {har_time:.4f}s | Predict count: {len(har_preds)}")
    benchmarks.append(
        {
            "Component": "HAR-RV (Fit + Predict)",
            "Device": "CPU",
            "Samples": len(X_train) + len(X_test),
            "Duration_s": round(har_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(X_test) / har_time, 1),
        }
    )

    # 4. GARCH(1,1)-t Baseline Benchmark
    print("\n[4/9] Benchmarking GARCH(1,1)-t Baseline (Fit + Out-of-Sample Predict)...")
    from indiafints.models.garch import GarchBaselineModel

    garch = GarchBaselineModel(model_type="GARCH", dist="StudentsT", horizon=5)
    t0 = time.perf_counter()
    garch.fit(X_train["ret_lag0"])
    garch_preds = garch.predict(X_val["ret_lag0"])
    t1 = time.perf_counter()
    garch_time = t1 - t0
    print(f"  Duration: {garch_time:.4f}s | Val samples: {len(garch_preds)}")
    benchmarks.append(
        {
            "Component": "GARCH(1,1)-t (Fit + Predict)",
            "Device": "CPU",
            "Samples": len(X_train) + len(X_val),
            "Duration_s": round(garch_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(X_val) / garch_time, 1),
        }
    )

    # 5. EGARCH(1,1)-t Baseline Benchmark
    print("\n[5/9] Benchmarking EGARCH(1,1)-t (Simulation Multi-Step)...")
    egarch = GarchBaselineModel(model_type="EGARCH", dist="StudentsT", horizon=5)
    t0 = time.perf_counter()
    egarch.fit(X_train["ret_lag0"])
    _ = egarch.predict(X_val["ret_lag0"].iloc[:100])  # slice for baseline benchmark
    t1 = time.perf_counter()
    egarch_time = t1 - t0
    print(f"  Duration (100 samples): {egarch_time:.4f}s")
    benchmarks.append(
        {
            "Component": "EGARCH(1,1)-t (Fit + 100 Sim Predicts)",
            "Device": "CPU",
            "Samples": len(X_train) + 100,
            "Duration_s": round(egarch_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(100 / egarch_time, 1),
        }
    )

    # 6. LightGBM Benchmark
    print("\n[6/9] Benchmarking LightGBM (Full 65 Features, 200 Trees)...")
    import lightgbm as lgb

    clean_mask = X_train.notna().all(axis=1) & y_train["target_log_rvol_5d"].notna()
    X_tr_c = X_train[clean_mask]
    y_tr_c = y_train["target_log_rvol_5d"][clean_mask]

    t0 = time.perf_counter()
    model_lgb = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )
    model_lgb.fit(X_tr_c, y_tr_c)
    lgb_preds = model_lgb.predict(X_test)
    t1 = time.perf_counter()
    lgb_time = t1 - t0
    print(f"  Duration: {lgb_time:.4f}s | Test samples: {len(lgb_preds)}")
    benchmarks.append(
        {
            "Component": "LightGBM (200 Trees, 65 feats)",
            "Device": "CPU",
            "Samples": len(X_tr_c) + len(X_test),
            "Duration_s": round(lgb_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(X_test) / lgb_time, 1),
        }
    )

    # 7. Deep Sequence Model Benchmark (LSTM 25 epochs)
    print("\n[7/9] Benchmarking LSTM Training (25 epochs, CPU execution)...")
    from indiafints.models.deep_models import DeepVolatilityModel

    lstm = DeepVolatilityModel(architecture="lstm", epochs=25, batch_size=32, device="cpu")
    t0 = time.perf_counter()
    lstm.fit(X_tr_c, y_tr_c)
    lstm_preds = lstm.predict(X_test)
    t1 = time.perf_counter()
    lstm_time = t1 - t0
    print(f"  Duration: {lstm_time:.4f}s | Test samples: {len(lstm_preds)}")
    benchmarks.append(
        {
            "Component": "LSTM Volatility Net (25 epochs)",
            "Device": "CPU (8 threads)",
            "Samples": len(X_tr_c) * 25,
            "Duration_s": round(lstm_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round((len(X_tr_c) * 25) / lstm_time, 1),
        }
    )

    # 8. Rolling Conformal Benchmark
    print("\n[8/9] Benchmarking Rolling Conformal Prediction (W=252 on 1,187 test obs)...")
    from indiafints.uncertainty.conformal import RollingConformalPredictor

    rcp = RollingConformalPredictor(alpha=0.05, window=252)
    val_log = y_val["target_log_rvol_5d"].values
    har_val_log = 0.5 * np.log(np.maximum(har.predict(X_val), 1e-12))
    har_test_log = 0.5 * np.log(np.maximum(har_preds, 1e-12))
    test_log = y_test["target_log_rvol_5d"].values

    t0 = time.perf_counter()
    conf_df = rcp.predict_rolling(val_log, har_val_log, har_test_log, test_log)
    t1 = time.perf_counter()
    conf_time = t1 - t0
    print(f"  Duration: {conf_time:.4f}s | Intervals generated: {len(conf_df)}")
    benchmarks.append(
        {
            "Component": "Rolling Conformal Inference (W=252)",
            "Device": "CPU",
            "Samples": len(conf_df),
            "Duration_s": round(conf_time, 4),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(conf_df) / conf_time, 1),
        }
    )

    # 9. VaR Backtesting Benchmark
    print("\n[9/9] Benchmarking VaR & ES Backtesting (Kupiec + Christoffersen)...")
    from indiafints.uncertainty.risk_metrics import (
        christoffersen_cc_test,
        compute_var_es,
        compute_violations,
    )

    test_dates = y_test.index
    var_es = compute_var_es(pd.Series(har_preds, index=test_dates), confidence_levels=(0.95, 0.99))
    ret_test = X_test["ret_lag0"].values
    var_95 = var_es["var_0.95"].values

    t0 = time.perf_counter()
    for _ in range(50):
        v = compute_violations(ret_test, var_95)
        _ = christoffersen_cc_test(v, alpha=0.05)
    t1 = time.perf_counter()
    var_time = (t1 - t0) / 50.0
    print(f"  Duration (per backtest): {var_time * 1000:.2f} ms")
    benchmarks.append(
        {
            "Component": "VaR / ES Kupiec & CC Backtest",
            "Device": "CPU",
            "Samples": len(ret_test),
            "Duration_s": round(var_time, 6),
            "RAM_MB": round(get_process_ram_mb(), 1),
            "Throughput_ops_per_s": round(len(ret_test) / var_time, 1),
        }
    )

    # Save to CSV
    keys = ["Component", "Device", "Samples", "Duration_s", "RAM_MB", "Throughput_ops_per_s"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(benchmarks)

    print("\n" + "=" * 70)
    print(f"✓ Baseline benchmarks saved to: {OUT_CSV}")
    print("=" * 70)


if __name__ == "__main__":
    main()
