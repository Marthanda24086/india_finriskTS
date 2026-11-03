"""CLI tool for live/latest volatility forecasting and risk quantification.

Executes:
1. Loads most recent feature vector (at origin t close, 15:30 IST).
2. Classifies ex-ante market regime (Calm, Normal, Turbulent).
3. Produces 5-day realised volatility point forecast (annualized %).
4. Outputs distribution-free rolling conformal prediction intervals (90%, 95%, 99%).
5. Outputs 1-day Value-at-Risk (95%, 99%) and Expected Shortfall thresholds.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

from indiafints.models.har import HarRvModel  # noqa: E402
from indiafints.uncertainty.conformal import RollingConformalPredictor  # noqa: E402
from indiafints.uncertainty.risk_metrics import compute_var_es  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IndiaFinTS-Risk: Live Volatility Forecast & Conformal Risk Quantification"
    )
    parser.add_argument(
        "--origin",
        type=str,
        default="latest",
        help="Date string YYYY-MM-DD or 'latest' for the most recent session.",
    )
    args = parser.parse_args()

    # Load data
    X_train = pd.read_parquet(PROC / "train_features_raw.parquet")
    y_train = pd.read_parquet(PROC / "train_targets.parquet")
    X_val = pd.read_parquet(PROC / "validation_features_raw.parquet")
    y_val = pd.read_parquet(PROC / "validation_targets.parquet")
    X_test = pd.read_parquet(PROC / "test_features_raw.parquet")
    y_test = pd.read_parquet(PROC / "test_targets.parquet")

    y_train_rv = y_train["target_rv_5d"]
    y_val_log = y_val["target_log_rvol_5d"]
    y_test_log = y_test["target_log_rvol_5d"]

    # Fit HAR-RV model on training set
    har = HarRvModel(mode="variance")
    har.fit(X_train, y_train_rv)
    har_val_rv = har.predict(X_val)
    har_test_rv = har.predict(X_test)

    har_val_log = 0.5 * np.log(np.maximum(har_val_rv, 1e-12))
    har_test_log = 0.5 * np.log(np.maximum(har_test_rv, 1e-12))

    # Rolling conformal calibration
    rcp_90 = RollingConformalPredictor(alpha=0.10, window=252)
    rcp_95 = RollingConformalPredictor(alpha=0.05, window=252)
    rcp_99 = RollingConformalPredictor(alpha=0.01, window=252)

    df_90 = rcp_90.predict_rolling(y_val_log.values, har_val_log, har_test_log, y_test_log.values)
    df_95 = rcp_95.predict_rolling(y_val_log.values, har_val_log, har_test_log, y_test_log.values)
    df_99 = rcp_99.predict_rolling(y_val_log.values, har_val_log, har_test_log, y_test_log.values)

    # Determine evaluation date
    if args.origin == "latest":
        idx_loc = -1
        target_date = X_test.index[-1]
    else:
        try:
            target_date = pd.Timestamp(args.origin)
            idx_loc = X_test.index.get_loc(target_date)
        except KeyError:
            print(f"Error: Date '{args.origin}' not found in out-of-sample test set.")
            sys.exit(1)

    # Selected observation metrics
    ann_factor = np.sqrt(252.0 / 5.0) * 100.0
    pred_rv = har_test_rv[idx_loc]
    pred_ann_vol = np.sqrt(max(pred_rv, 1e-12)) * ann_factor

    # Conformal bounds (annualized %)
    lo_90 = np.sqrt(max(df_90["lower_rv"].iloc[idx_loc], 1e-12)) * ann_factor
    hi_90 = np.sqrt(max(df_90["upper_rv"].iloc[idx_loc], 1e-12)) * ann_factor
    lo_95 = np.sqrt(max(df_95["lower_rv"].iloc[idx_loc], 1e-12)) * ann_factor
    hi_95 = np.sqrt(max(df_95["upper_rv"].iloc[idx_loc], 1e-12)) * ann_factor
    lo_99 = np.sqrt(max(df_99["lower_rv"].iloc[idx_loc], 1e-12)) * ann_factor
    hi_99 = np.sqrt(max(df_99["upper_rv"].iloc[idx_loc], 1e-12)) * ann_factor

    # Value-at-Risk & Expected Shortfall (1-day)
    var_es = compute_var_es(
        pd.Series([pred_rv], index=[target_date]), confidence_levels=(0.95, 0.99)
    )
    var_95 = float(var_es["var_0.95"].iloc[0]) * 100.0
    es_95 = float(var_es["es_0.95"].iloc[0]) * 100.0
    var_99 = float(var_es["var_0.99"].iloc[0]) * 100.0
    es_99 = float(var_es["es_0.99"].iloc[0]) * 100.0

    # Ex-ante regime
    vix_val = float(X_test["cross_vix_level"].iloc[idx_loc])
    if vix_val < 15.90:
        regime = "CALM (Low Volatility)"
    elif vix_val < 21.03:
        regime = "NORMAL (Moderate Volatility)"
    else:
        regime = "TURBULENT (High Volatility Stress)"

    date_str = (
        target_date.strftime("%Y-%m-%d")
        if hasattr(target_date, "strftime")
        else str(target_date)[:10]
    )

    # CLI Output formatting
    print("=" * 68)
    print("   INDIAFINTS-RISK: NIFTY 50 VOLATILITY & RISK QUANTIFICATION")
    print("=" * 68)
    print(f" Forecast Origin:        {date_str} (NSE 15:30 IST Close)")
    print(f" Current India VIX:      {vix_val:.2f}")
    print(f" Ex-Ante Market Regime:  {regime}")
    print("-" * 68)
    print(f" 5-Day RV Point Forecast:    {pred_rv:.6e} (variance scale)")
    print(f" 5-Day Annualized Volatility: {pred_ann_vol:.2f} %")
    print("-" * 68)
    print(" ROLLING CONFORMAL PREDICTION INTERVALS (Non-Parametric):")
    print(
        f"  • 90% Confidence Interval: [{lo_90:5.2f} %, {hi_90:5.2f} %] (width: {hi_90 - lo_90:.2f} pp)"
    )
    print(
        f"  • 95% Confidence Interval: [{lo_95:5.2f} %, {hi_95:5.2f} %] (width: {hi_95 - lo_95:.2f} pp)"
    )
    print(
        f"  • 99% Confidence Interval: [{lo_99:5.2f} %, {hi_99:5.2f} %] (width: {hi_99 - lo_99:.2f} pp)"
    )
    print("-" * 68)
    print(" 1-DAY VALUE-AT-RISK (VaR) & EXPECTED SHORTFALL (ES):")
    print(f"  • 95% VaR (1-day loss cutoff): {var_95:.2f} %  |  95% ES: {es_95:.2f} %")
    print(f"  • 99% VaR (1-day loss cutoff): {var_99:.2f} %  |  99% ES: {es_99:.2f} %")
    print("=" * 68)


if __name__ == "__main__":
    main()
