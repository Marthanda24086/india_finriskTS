"""Script to train and evaluate deep sequence models (LSTM, PatchTST, iTransformer) testing Hypothesis H3."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from indiafints.models.deep_models import DeepVolatilityModel
from indiafints.models.evaluation import diebold_mariano_test, evaluate_forecasts
from indiafints.models.har import HarRvModel
from indiafints.models.ml_models import TreeVolatilityModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def run_deep_experiments(
    processed_dir: str = "data/processed", reports_dir: str = "reports"
) -> None:
    proc_path = Path(processed_dir)
    rep_path = Path(reports_dir)
    runs_path = Path("runs")

    rep_tables = rep_path / "tables"
    rep_figures = rep_path / "figures"
    for d in [rep_tables, rep_figures, runs_path]:
        d.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold green]Loading datasets for Phase 5 Deep Sequence experiments...[/bold green]"
    )
    X_train_scaled = pd.read_parquet(proc_path / "train_features_scaled.parquet")
    X_train_raw = pd.read_parquet(proc_path / "train_features_raw.parquet")
    y_train = pd.read_parquet(proc_path / "train_targets.parquet")

    X_val_scaled = pd.read_parquet(proc_path / "validation_features_scaled.parquet")
    X_val_raw = pd.read_parquet(proc_path / "validation_features_raw.parquet")
    y_val = pd.read_parquet(proc_path / "validation_targets.parquet")

    target_log_train = y_train["target_log_rvol_5d"]
    target_var_train = y_train["target_rv_5d"]
    target_var_val = y_val["target_rv_5d"]

    # Select top 12 informative features for CPU-efficient sequence modeling
    feature_cols = [
        "ret_lag0",
        "ret_abs_lag0",
        "vol_roll_std_5d",
        "vol_roll_std_20d",
        "vol_downside_semivar_20d",
        "vol_drawdown_20d",
        "vol_parkinson_20d",
        "cross_bank_ret_lag0",
        "cross_bank_corr_20d",
        "cross_vix_level",
        "cross_vix_diff_1d",
        "cross_vrp_spread_20d",
    ]
    X_train_seq = X_train_scaled[feature_cols]
    X_val_seq = X_val_scaled[feature_cols]

    # 1. Benchmark: HAR-RV & LightGBM
    console.print("[bold cyan]Fitting baselines (HAR-RV & LightGBM)...[/bold cyan]")
    har_model = HarRvModel(mode="variance").fit(X_train_raw["ret_lag0"], target_var_train)
    har_preds = har_model.predict(X_val_raw["ret_lag0"])

    lgb_model = TreeVolatilityModel(
        model_type="lightgbm",
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
    ).fit(X_train_scaled, target_log_train)
    lgb_preds = lgb_model.predict(X_val_scaled)

    all_preds = {
        "HAR-RV (Econometric Baseline)": har_preds,
        "LightGBM (Tree Benchmark)": lgb_preds,
    }

    # 2. Deep Sequence Models
    deep_models = {
        "LSTM (2-layer, H=48)": DeepVolatilityModel(
            architecture="lstm",
            lookback=30,
            epochs=25,
            batch_size=32,
            learning_rate=0.001,
        ),
        "PatchTST (Channel-Indep)": DeepVolatilityModel(
            architecture="patchtst",
            lookback=30,
            epochs=25,
            batch_size=32,
            learning_rate=0.001,
        ),
        "iTransformer (Variate-Attn)": DeepVolatilityModel(
            architecture="itransformer",
            lookback=30,
            epochs=25,
            batch_size=32,
            learning_rate=0.001,
        ),
    }

    for name, model in deep_models.items():
        console.print(f"[bold magenta]Training {name} on CPU...[/bold magenta]")
        model.fit(X_train_seq, target_log_train)
        preds = model.predict(X_val_seq)
        all_preds[name] = preds

    # 3. Evaluation & Diebold-Mariano tests vs LightGBM
    results_list = []
    for name, p in all_preds.items():
        metrics = evaluate_forecasts(target_var_val, p)
        # DM test vs LightGBM
        if name == "LightGBM (Tree Benchmark)":
            dm_stat, p_val = 0.0, 1.0
        else:
            dm_stat, p_val = diebold_mariano_test(target_var_val, p, lgb_preds, loss="qlike", h=5)

        metrics["model"] = name
        metrics["dm_stat_vs_lgb"] = dm_stat
        metrics["dm_pval_vs_lgb"] = p_val
        results_list.append(metrics)

    # 4. Display Summary Table
    table = Table(
        title="Hypothesis H3: Deep Sequence Models vs. Gradient Boosting (2020–2021 COVID Shock)"
    )
    table.add_column("Architecture", style="cyan")
    table.add_column("QLIKE", style="magenta")
    table.add_column("MSE (x10^-6)", style="yellow")
    table.add_column("Vol MAE (%)", style="green")
    table.add_column("Vol RMSE (%)", style="green")
    table.add_column("DM Stat vs LGB", style="white")
    table.add_column("DM p-value", style="white")

    for res in results_list:
        table.add_row(
            res["model"],
            f"{res['qlike']:.4f}",
            f"{res['mse_var'] * 1e6:.2f}",
            f"{res['mae_vol_annual_pct']:.2f}%",
            f"{res['rmse_vol_annual_pct']:.2f}%",
            f"{res['dm_stat_vs_lgb']:+.3f}",
            f"{res['dm_pval_vs_lgb']:.4f}",
        )
    console.print(table)

    # Save Markdown Table
    md_table = [
        "# Phase 5: Deep Sequence Models Evaluation (Testing Hypothesis H3)",
        "",
        "Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading sessions).",
        "",
        "| Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs LightGBM | DM p-value |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results_list:
        md_table.append(
            f"| **{r['model']}** | {r['qlike']:.4f} | {r['mse_var'] * 1e6:.2f} | "
            f"{r['mae_vol_annual_pct']:.2f}% | {r['rmse_vol_annual_pct']:.2f}% | "
            f"{r['dm_stat_vs_lgb']:+.3f} | {r['dm_pval_vs_lgb']:.4f} |"
        )
    md_table.append("")
    # Check H3 status: Did any deep model significantly beat LightGBM (DM stat < 0 with p < 0.05)?
    deep_beat_lgb = any(
        r["dm_stat_vs_lgb"] < 0 and r["dm_pval_vs_lgb"] < 0.05
        for r in results_list
        if r["model"] not in ["HAR-RV (Econometric Baseline)", "LightGBM (Tree Benchmark)"]
    )
    md_table.append(
        f"**Hypothesis H3 Verdict**: {'FALSIFIED (Deep model beat LightGBM)' if deep_beat_lgb else 'SUPPORTED (On ~2,800 daily training samples, deep sequence models did not significantly beat gradient boosting).'}"
    )

    with open(rep_tables / "phase5_deep_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_table))

    # Save Predictions
    df_preds = pd.DataFrame(all_preds, index=X_val_scaled.index)
    df_preds["true_rv_5d"] = target_var_val
    df_preds.to_parquet(runs_path / "deep_validation_preds.parquet")

    # Generate Visualization
    ann_factor = np.sqrt(252.0 / 5.0) * 100.0
    plt.figure(figsize=(12, 5.5), dpi=150)
    plt.plot(
        X_val_scaled.index,
        np.sqrt(target_var_val) * ann_factor,
        label="True Realised Vol (5d)",
        color="black",
        linewidth=1.2,
        alpha=0.6,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(lgb_preds) * ann_factor,
        label="LightGBM (Tree Benchmark)",
        color="#2ca02c",
        linewidth=1.2,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(all_preds["PatchTST (Channel-Indep)"]) * ann_factor,
        label="PatchTST",
        color="#1f77b4",
        linestyle="--",
        linewidth=1.0,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(all_preds["iTransformer (Variate-Attn)"]) * ann_factor,
        label="iTransformer",
        color="#9467bd",
        linestyle=":",
        linewidth=1.0,
    )
    plt.title("Deep Sequence Models vs Gradient Boosting: 5-Day Annualised Volatility (2020–2021)")
    plt.ylabel("Annualised Volatility (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rep_figures / "deep_vs_lightgbm.png")
    plt.close()

    console.print(
        f"[bold cyan]Deep experiment report saved to {rep_tables / 'phase5_deep_results.md'}[/bold cyan]"
    )
    console.print(f"[bold cyan]Plot saved to {rep_figures / 'deep_vs_lightgbm.png'}[/bold cyan]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 5 Deep Sequence experiments.")
    parser.add_argument("--processed", default="data/processed", help="Path to processed data")
    parser.add_argument("--reports", default="reports", help="Path to reports directory")
    args = parser.parse_args()

    run_deep_experiments(processed_dir=args.processed, reports_dir=args.reports)
