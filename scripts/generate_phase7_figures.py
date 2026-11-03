"""Generate Phase 7 Uncertainty & Risk Visualizations.

Produces:
1. reports/figures/conformal_prediction_intervals.png
   - True realised volatility vs. point forecast and rolling conformal prediction intervals (90% & 95%).
   - Bottom subplot showing dynamic adaptation of nonconformity quantile q_t across regimes.
2. reports/figures/var_backtest_breaches.png
   - NIFTY 50 daily returns on test period (2022-2026) vs 95% and 99% VaR thresholds.
   - Red breach points highlighting violation events.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

from indiafints.models.har import HarRvModel  # noqa: E402
from indiafints.uncertainty.conformal import RollingConformalPredictor  # noqa: E402
from indiafints.uncertainty.risk_metrics import compute_var_es, compute_violations  # noqa: E402

print("Loading data for Phase 7 visualizations...")
X_train = pd.read_parquet(PROC / "train_features_raw.parquet")
y_train = pd.read_parquet(PROC / "train_targets.parquet")
X_val = pd.read_parquet(PROC / "validation_features_raw.parquet")
y_val = pd.read_parquet(PROC / "validation_targets.parquet")
X_test = pd.read_parquet(PROC / "test_features_raw.parquet")
y_test = pd.read_parquet(PROC / "test_targets.parquet")

y_train_rv = y_train["target_rv_5d"]
y_val_log = y_val["target_log_rvol_5d"]
y_val_rv = y_val["target_rv_5d"]
y_test_log = y_test["target_log_rvol_5d"]
y_test_rv = y_test["target_rv_5d"]
y_test_ann_rvol = y_test["target_annualized_rvol_5d"]

# Fit HAR-RV model
print("Fitting HAR-RV...")
har = HarRvModel(mode="variance")
har.fit(X_train, y_train_rv)
har_val_rv = har.predict(X_val)
har_test_rv = har.predict(X_test)

har_val_log = 0.5 * np.log(np.maximum(har_val_rv, 1e-12))
har_test_log = 0.5 * np.log(np.maximum(har_test_rv, 1e-12))

# ---------------------------------------------------------------------------
# Figure 1: Rolling Conformal Prediction Intervals
# ---------------------------------------------------------------------------
print("Generating Conformal Prediction Intervals plot...")

rcp_90 = RollingConformalPredictor(alpha=0.10, window=252)
rcp_95 = RollingConformalPredictor(alpha=0.05, window=252)

df_90 = rcp_90.predict_rolling(y_val_log.values, har_val_log, har_test_log, y_test_log.values)
df_95 = rcp_95.predict_rolling(y_val_log.values, har_val_log, har_test_log, y_test_log.values)

# Convert bounds to annualized volatility scale (%)
ann_factor = np.sqrt(252.0 / 5.0) * 100.0
test_dates = y_test.index

true_ann_vol = y_test_ann_rvol.values
pred_ann_vol = np.sqrt(np.maximum(har_test_rv, 1e-12)) * ann_factor

lo_90_ann = np.sqrt(np.maximum(df_90["lower_rv"].values, 1e-12)) * ann_factor
hi_90_ann = np.sqrt(np.maximum(df_90["upper_rv"].values, 1e-12)) * ann_factor

lo_95_ann = np.sqrt(np.maximum(df_95["lower_rv"].values, 1e-12)) * ann_factor
hi_95_ann = np.sqrt(np.maximum(df_95["upper_rv"].values, 1e-12)) * ann_factor

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
)

# Top panel: Volatility forecasts and conformal intervals
ax1.fill_between(
    test_dates,
    lo_95_ann,
    hi_95_ann,
    color="#d1e5f0",
    alpha=0.6,
    label="95% Rolling Conformal Interval",
)
ax1.fill_between(
    test_dates,
    lo_90_ann,
    hi_90_ann,
    color="#92c5de",
    alpha=0.6,
    label="90% Rolling Conformal Interval",
)
ax1.plot(test_dates, pred_ann_vol, color="#2166ac", lw=1.5, label="HAR-RV Point Forecast")
ax1.plot(
    test_dates,
    true_ann_vol,
    color="#050505",
    lw=0.9,
    alpha=0.8,
    label="Realised Volatility (5-day)",
)

ax1.set_title(
    "NIFTY 50: Rolling Conformal Prediction Intervals (Frozen Test Period: 2022–2026)",
    fontsize=13,
    fontweight="bold",
)
ax1.set_ylabel("Annualized Volatility (%)", fontsize=11)
ax1.set_ylim(0, 50)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper left", framealpha=0.9)

# Bottom panel: Rolling nonconformity quantile q_t adaptation
ax2.plot(test_dates, df_90["q_used"].values, color="#4393c3", lw=1.2, label="90% Quantile $q_t$")
ax2.plot(test_dates, df_95["q_used"].values, color="#b2182b", lw=1.2, label="95% Quantile $q_t$")
ax2.set_title(
    "Dynamic Adaptation of Nonconformity Score Quantile ($W=252$ Rolling Window)", fontsize=11
)
ax2.set_xlabel("Date", fontsize=11)
ax2.set_ylabel("Quantile $q_t$", fontsize=10)
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper left")

plt.tight_layout()
fig1_path = FIGS / "conformal_prediction_intervals.png"
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"  ✓ Saved: {fig1_path}")

# ---------------------------------------------------------------------------
# Figure 2: VaR Backtesting & Breach Visualisation
# ---------------------------------------------------------------------------
print("Generating VaR Backtesting plot...")

nifty_raw = pd.read_parquet(RAW / "NSEI_2008-01-01_2026-11-01.parquet")
nifty_raw.index = pd.to_datetime(nifty_raw.index)
close_col = "Close" if "Close" in nifty_raw.columns else nifty_raw.columns[0]
returns_all = np.log(nifty_raw[close_col]).diff().dropna()
returns_test = returns_all.reindex(test_dates)

var_es = compute_var_es(pd.Series(har_test_rv, index=test_dates), confidence_levels=(0.95, 0.99))
var_95 = var_es["var_0.95"].values
var_99 = var_es["var_0.99"].values

ret_vals = returns_test.values
viol_95 = compute_violations(ret_vals, var_95)
viol_99 = compute_violations(ret_vals, var_99)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    test_dates,
    ret_vals * 100,
    color="#999999",
    lw=0.7,
    alpha=0.7,
    label="NIFTY 50 Daily Return (%)",
)
ax.plot(
    test_dates, -var_95 * 100, color="#d95f02", lw=1.4, linestyle="--", label="95% VaR Threshold"
)
ax.plot(
    test_dates, -var_99 * 100, color="#e41a1c", lw=1.4, linestyle="-.", label="99% VaR Threshold"
)

# Highlight breaches
breach_mask_95 = viol_95 == 1
breach_mask_99 = viol_99 == 1

ax.scatter(
    test_dates[breach_mask_95],
    ret_vals[breach_mask_95] * 100,
    color="#d95f02",
    s=25,
    zorder=5,
    label=f"95% VaR Breach (N={viol_95.sum()})",
)
ax.scatter(
    test_dates[breach_mask_99],
    ret_vals[breach_mask_99] * 100,
    color="#e41a1c",
    marker="^",
    s=45,
    zorder=6,
    label=f"99% VaR Breach (N={viol_99.sum()})",
)

ax.axhline(0, color="black", lw=0.6, linestyle=":")
ax.set_title(
    "NIFTY 50: Out-of-Sample Value-at-Risk Backtest (2022–2026 Test Period)",
    fontsize=13,
    fontweight="bold",
)
ax.set_ylabel("Daily Return (%)", fontsize=11)
ax.set_xlabel("Date", fontsize=11)
ax.set_ylim(-6.5, 4.5)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(loc="lower left", framealpha=0.9)

# Annotation box with Kupiec / Christoffersen summary
stats_text = (
    "Backtest Performance Summary:\n"
    "• Test Observations: 1,187 trading days\n"
    "• 95% VaR Breaches: 20 (1.685% vs 5.0% nominal)\n"
    "  Kupiec LR: 36.55 (p < 0.0001) | Christoffersen LR: 37.24\n"
    "• 99% VaR Breaches: 4 (0.337% vs 1.0% nominal)\n"
    "  Kupiec LR: 7.09 (p = 0.0077)  | Christoffersen LR: 7.12\n"
    "• Verdict: Structurally Conservative (Over-reserved)"
)
ax.text(
    0.985,
    0.04,
    stats_text,
    transform=ax.transAxes,
    fontsize=9.5,
    verticalalignment="bottom",
    horizontalalignment="right",
    bbox={
        "boxstyle": "round,pad=0.5",
        "facecolor": "#f7f7f7",
        "edgecolor": "#cccccc",
        "alpha": 0.9,
    },
)

plt.tight_layout()
fig2_path = FIGS / "var_backtest_breaches.png"
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"  ✓ Saved: {fig2_path}")

print("Phase 7 figures generation complete!")
