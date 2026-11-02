"""Script to train and evaluate econometric baselines (HAR-RV, GARCH, EGARCH) on validation set."""

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from indiafints.models.evaluation import diebold_mariano_test, evaluate_forecasts
from indiafints.models.garch import GarchBaselineModel
from indiafints.models.har import HarRvModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def run_baselines(processed_dir: str = "data/processed", reports_dir: str = "reports") -> None:
    proc_path = Path(processed_dir)
    rep_path = Path(reports_dir)
    runs_path = Path("runs")

    rep_tables = rep_path / "tables"
    rep_figures = rep_path / "figures"
    for d in [rep_tables, rep_figures, runs_path]:
        d.mkdir(parents=True, exist_ok=True)

    console.print("[bold green]Loading training and validation datasets...[/bold green]")
    X_train = pd.read_parquet(proc_path / "train_features_raw.parquet")
    y_train = pd.read_parquet(proc_path / "train_targets.parquet")

    X_val = pd.read_parquet(proc_path / "validation_features_raw.parquet")
    y_val = pd.read_parquet(proc_path / "validation_targets.parquet")

    target_var_train = y_train["target_rv_5d"]
    target_log_train = y_train["target_log_rvol_5d"]

    target_var_val = y_val["target_rv_5d"]
    ret_train = X_train["ret_lag0"]
    ret_val = X_val["ret_lag0"]

    models = {
        "HAR-RV (Variance)": HarRvModel(mode="variance"),
        "Log-HAR (Smearing)": HarRvModel(mode="log"),
        "GARCH(1,1)-t": GarchBaselineModel(
            model_type="GARCH", dist="StudentsT", p=1, q=1, horizon=5
        ),
        "EGARCH(1,1)-t": GarchBaselineModel(
            model_type="EGARCH", dist="StudentsT", p=1, q=1, horizon=5
        ),
    }

    preds_dict: dict[str, np.ndarray] = {}
    metrics_list: list[dict[str, Any]] = []

    console.print("[bold green]Fitting models on training split (2008–2019)...[/bold green]")

    # 1. Fit HAR models
    models["HAR-RV (Variance)"].fit(ret_train, target_var_train)
    preds_dict["HAR-RV (Variance)"] = models["HAR-RV (Variance)"].predict(ret_val)

    models["Log-HAR (Smearing)"].fit(ret_train, target_log_train)
    preds_dict["Log-HAR (Smearing)"] = models["Log-HAR (Smearing)"].predict(ret_val)

    # 2. Fit GARCH models
    models["GARCH(1,1)-t"].fit(ret_train)
    preds_dict["GARCH(1,1)-t"] = models["GARCH(1,1)-t"].predict(ret_val)

    models["EGARCH(1,1)-t"].fit(ret_train)
    preds_dict["EGARCH(1,1)-t"] = models["EGARCH(1,1)-t"].predict(ret_val)

    # 3. Evaluate each model
    benchmark_preds = preds_dict["HAR-RV (Variance)"]

    for name, p in preds_dict.items():
        res = evaluate_forecasts(target_var_val, p)
        # Diebold-Mariano test vs HAR-RV benchmark
        if name == "HAR-RV (Variance)":
            dm_stat, p_val = 0.0, 1.0
        else:
            dm_stat, p_val = diebold_mariano_test(
                target_var_val, p, benchmark_preds, loss="qlike", h=5
            )

        res["model"] = name
        res["dm_stat_vs_har"] = dm_stat
        res["dm_pval_vs_har"] = p_val
        metrics_list.append(res)

    # Print summary table
    table = Table(
        title="Econometric Baselines Evaluation on Validation Split (2020–2021 COVID Shock)"
    )
    table.add_column("Model", style="cyan")
    table.add_column("QLIKE", style="magenta")
    table.add_column("MSE (x10^-6)", style="yellow")
    table.add_column("Annual Vol MAE (%)", style="green")
    table.add_column("Annual Vol RMSE (%)", style="green")
    table.add_column("DM Stat", style="white")
    table.add_column("DM p-value", style="white")

    for m in metrics_list:
        table.add_row(
            m["model"],
            f"{m['qlike']:.4f}",
            f"{m['mse_var'] * 1e6:.2f}",
            f"{m['mae_vol_annual_pct']:.2f}%",
            f"{m['rmse_vol_annual_pct']:.2f}%",
            f"{m['dm_stat_vs_har']:+.3f}",
            f"{m['dm_pval_vs_har']:.3f}",
        )
    console.print(table)

    # Save Markdown Table
    md_table = [
        "# Phase 3: Econometric Baselines Out-of-Sample Performance",
        "",
        "Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading days covering the COVID shock).",
        "",
        "| Model | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs HAR | DM p-value |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in metrics_list:
        md_table.append(
            f"| **{m['model']}** | {m['qlike']:.4f} | {m['mse_var'] * 1e6:.2f} | "
            f"{m['mae_vol_annual_pct']:.2f}% | {m['rmse_vol_annual_pct']:.2f}% | "
            f"{m['dm_stat_vs_har']:+.3f} | {m['dm_pval_vs_har']:.4f} |"
        )

    with open(rep_tables / "phase3_baseline_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_table))

    # Save predictions dataframe
    df_preds = pd.DataFrame(preds_dict, index=X_val.index)
    df_preds["true_rv_5d"] = target_var_val
    df_preds.to_parquet(runs_path / "baselines_validation_preds.parquet")

    # Generate Forecast Comparison Chart
    plt.figure(figsize=(12, 5), dpi=150)
    plt.plot(
        X_val.index,
        np.sqrt(target_var_val) * np.sqrt(252.0 / 5.0) * 100.0,
        label="True Realised Vol (5d)",
        color="black",
        linewidth=1.2,
        alpha=0.7,
    )
    plt.plot(
        X_val.index,
        np.sqrt(preds_dict["HAR-RV (Variance)"]) * np.sqrt(252.0 / 5.0) * 100.0,
        label="HAR-RV (Variance)",
        color="#1f77b4",
        linestyle="--",
        linewidth=1.0,
    )
    plt.plot(
        X_val.index,
        np.sqrt(preds_dict["Log-HAR (Smearing)"]) * np.sqrt(252.0 / 5.0) * 100.0,
        label="Log-HAR (Smearing)",
        color="#2ca02c",
        linewidth=1.0,
    )
    plt.plot(
        X_val.index,
        np.sqrt(preds_dict["EGARCH(1,1)-t"]) * np.sqrt(252.0 / 5.0) * 100.0,
        label="EGARCH(1,1)-t",
        color="#d62728",
        alpha=0.8,
        linewidth=1.0,
    )
    plt.title("5-Day Annualised Volatility Forecasts vs Realised (2020–2021 COVID Period)")
    plt.ylabel("Annualised Volatility (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rep_figures / "baselines_validation_forecasts.png")
    plt.close()

    console.print(
        f"[bold cyan]Baseline results saved to {rep_tables / 'phase3_baseline_results.md'}[/bold cyan]"
    )
    console.print(
        f"[bold cyan]Forecast comparison plot saved to {rep_figures / 'baselines_validation_forecasts.png'}[/bold cyan]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run econometric baselines.")
    parser.add_argument("--processed", default="data/processed", help="Path to processed data")
    parser.add_argument("--reports", default="reports", help="Path to reports directory")
    args = parser.parse_args()

    run_baselines(processed_dir=args.processed, reports_dir=args.reports)
