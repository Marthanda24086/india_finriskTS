"""Pipeline script to execute Phase 4 ML experiments (testing Hypotheses H1 & H2)."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from indiafints.models.evaluation import diebold_mariano_test, evaluate_forecasts
from indiafints.models.har import HarRvModel
from indiafints.models.ml_models import LinearVolatilityModel, TreeVolatilityModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def get_feature_subsets(all_features: list[str]) -> dict[str, list[str]]:
    """Defines feature subsets for Hypothesis H1 cross-asset information ablation."""
    nifty_only = [f for f in all_features if not f.startswith("cross_")]
    nifty_plus_bank = [
        f for f in all_features if not (f.startswith("cross_vix") or f.startswith("cross_vrp"))
    ]
    full_multivariate = list(all_features)
    return {
        "NIFTY Only (44 feats)": nifty_only,
        "NIFTY + Bank (52 feats)": nifty_plus_bank,
        "Full Multivariate (65 feats)": full_multivariate,
    }


def run_experiments(processed_dir: str = "data/processed", reports_dir: str = "reports") -> None:
    proc_path = Path(processed_dir)
    rep_path = Path(reports_dir)
    runs_path = Path("runs")

    rep_tables = rep_path / "tables"
    rep_figures = rep_path / "figures"
    for d in [rep_tables, rep_figures, runs_path]:
        d.mkdir(parents=True, exist_ok=True)

    console.print("[bold green]Loading scaled training and validation datasets...[/bold green]")
    X_train_scaled = pd.read_parquet(proc_path / "train_features_scaled.parquet")
    X_train_raw = pd.read_parquet(proc_path / "train_features_raw.parquet")
    y_train = pd.read_parquet(proc_path / "train_targets.parquet")

    X_val_scaled = pd.read_parquet(proc_path / "validation_features_scaled.parquet")
    X_val_raw = pd.read_parquet(proc_path / "validation_features_raw.parquet")
    y_val = pd.read_parquet(proc_path / "validation_targets.parquet")

    target_log_train = y_train["target_log_rvol_5d"]
    target_var_train = y_train["target_rv_5d"]
    target_var_val = y_val["target_rv_5d"]
    ret_train = X_train_raw["ret_lag0"]
    ret_val = X_val_raw["ret_lag0"]

    # -------------------------------------------------------------
    # 1. Benchmark: HAR-RV (Variance) from Phase 3
    # -------------------------------------------------------------
    console.print("[bold green]Fitting benchmark HAR-RV...[/bold green]")
    har_model = HarRvModel(mode="variance").fit(ret_train, target_var_train)
    har_preds = har_model.predict(ret_val)
    har_metrics = evaluate_forecasts(target_var_val, har_preds)

    # -------------------------------------------------------------
    # 2. Experiment 1: Hypothesis H1 Cross-Asset Feature Ablation
    # -------------------------------------------------------------
    console.print("[bold cyan]Running Experiment 1: Hypothesis H1 Feature Ablation...[/bold cyan]")
    feature_subsets = get_feature_subsets(list(X_train_scaled.columns))
    ablation_results = []
    ablation_preds = {}

    for subset_name, cols in feature_subsets.items():
        # Fit LightGBM on this subset
        model = TreeVolatilityModel(
            model_type="lightgbm",
            n_estimators=200,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
        )
        model.fit(X_train_scaled[cols], target_log_train)
        preds = model.predict(X_val_scaled[cols])
        ablation_preds[subset_name] = preds

        metrics = evaluate_forecasts(target_var_val, preds)
        metrics["subset"] = subset_name
        metrics["n_features"] = len(cols)
        ablation_results.append(metrics)

    # Test H1: Diebold-Mariano test between NIFTY Only and Full Multivariate
    preds_nifty_only = ablation_preds["NIFTY Only (44 feats)"]
    preds_full_multi = ablation_preds["Full Multivariate (65 feats)"]
    dm_stat_h1, pval_h1 = diebold_mariano_test(
        target_var_val, preds_nifty_only, preds_full_multi, loss="qlike", h=5
    )

    # Print Ablation Table
    table_h1 = Table(
        title="Hypothesis H1: Cross-Asset Information Ablation (LightGBM on Validation Set)"
    )
    table_h1.add_column("Feature Set", style="cyan")
    table_h1.add_column("Features", style="yellow")
    table_h1.add_column("QLIKE", style="magenta")
    table_h1.add_column("MSE (x10^-6)", style="green")
    table_h1.add_column("Vol MAE (% ann)", style="green")
    table_h1.add_column("Vol RMSE (% ann)", style="green")

    for res in ablation_results:
        table_h1.add_row(
            res["subset"],
            str(res["n_features"]),
            f"{res['qlike']:.4f}",
            f"{res['mse_var'] * 1e6:.2f}",
            f"{res['mae_vol_annual_pct']:.2f}%",
            f"{res['rmse_vol_annual_pct']:.2f}%",
        )
    console.print(table_h1)

    h1_supported = ablation_results[-1]["qlike"] < ablation_results[0]["qlike"] and pval_h1 < 0.05
    console.print(
        f"[bold]H1 Status[/bold]: DM Stat = {dm_stat_h1:+.3f}, p-value = {pval_h1:.4f} -> "
        f"{'[green]SUPPORTED[/green]' if h1_supported else '[yellow]NOT STATISTICALLY SIGNIFICANT (Fail to reject null)[/yellow]'}"
    )

    # Save Ablation Markdown
    md_h1 = [
        "# Phase 4: Hypothesis H1 Feature Set Ablation Study",
        "",
        "Tests whether incorporating Bank NIFTY and India VIX features significantly reduces out-of-sample QLIKE.",
        "",
        "| Feature Configuration | Features | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) |",
        "|---|---|---|---|---|---|",
    ]
    for r in ablation_results:
        md_h1.append(
            f"| **{r['subset']}** | {r['n_features']} | {r['qlike']:.4f} | "
            f"{r['mse_var'] * 1e6:.2f} | {r['mae_vol_annual_pct']:.2f}% | {r['rmse_vol_annual_pct']:.2f}% |"
        )
    md_h1.append("")
    md_h1.append(
        f"**Hypothesis H1 Decision**: Diebold-Mariano test between NIFTY Only and Full Multivariate: "
        f"DM Statistic = `{dm_stat_h1:+.3f}`, p-value = `{pval_h1:.4f}`. "
        f"{'H1 Supported.' if h1_supported else 'H1 Falsified/Unproven on Validation Period (No statistically significant edge over target-only features).'}"
    )
    with open(rep_tables / "phase4_h1_ablation.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_h1))

    # -------------------------------------------------------------
    # 3. Experiment 2: ML Models vs Econometric Benchmark (Hypothesis H2)
    # -------------------------------------------------------------
    console.print("[bold cyan]Running Experiment 2: ML vs Econometrics Benchmark...[/bold cyan]")
    ml_models = {
        "HAR-RV (Variance) [Baseline]": har_model,
        "Ridge (alpha=1.0)": LinearVolatilityModel(model_type="ridge", alpha=1.0),
        "Lasso (alpha=0.01)": LinearVolatilityModel(model_type="lasso", alpha=0.01),
        "ElasticNet (alpha=0.01)": LinearVolatilityModel(
            model_type="elasticnet", alpha=0.01, l1_ratio=0.5
        ),
        "Random Forest (N=200)": TreeVolatilityModel(
            model_type="random_forest", n_estimators=200, max_depth=4
        ),
        "LightGBM (Full Features)": TreeVolatilityModel(
            model_type="lightgbm", n_estimators=200, max_depth=4
        ),
    }

    ml_preds = {"HAR-RV (Variance) [Baseline]": har_preds}
    ml_metrics_list = []

    # Evaluate HAR-RV first
    har_res = har_metrics.copy()
    har_res["model"] = "HAR-RV (Variance) [Baseline]"
    har_res["dm_stat_vs_har"] = 0.0
    har_res["dm_pval_vs_har"] = 1.0
    ml_metrics_list.append(har_res)

    for name, model in ml_models.items():
        if name.startswith("HAR-RV"):
            continue
        console.print(f"  Training {name}...")
        model.fit(X_train_scaled, target_log_train)
        preds = model.predict(X_val_scaled)
        ml_preds[name] = preds

        metrics = evaluate_forecasts(target_var_val, preds)
        dm_stat, p_val = diebold_mariano_test(target_var_val, har_preds, preds, loss="qlike", h=5)
        metrics["model"] = name
        metrics["dm_stat_vs_har"] = dm_stat
        metrics["dm_pval_vs_har"] = p_val
        ml_metrics_list.append(metrics)

    # Print ML vs Econometrics Table
    table_ml = Table(
        title="Hypothesis H2: ML vs Econometrics Out-of-Sample Performance (2020–2021 COVID)"
    )
    table_ml.add_column("Model Architecture", style="cyan")
    table_ml.add_column("QLIKE", style="magenta")
    table_ml.add_column("MSE (x10^-6)", style="yellow")
    table_ml.add_column("Vol MAE (%)", style="green")
    table_ml.add_column("Vol RMSE (%)", style="green")
    table_ml.add_column("DM Stat vs HAR", style="white")
    table_ml.add_column("DM p-value", style="white")

    for m in ml_metrics_list:
        table_ml.add_row(
            m["model"],
            f"{m['qlike']:.4f}",
            f"{m['mse_var'] * 1e6:.2f}",
            f"{m['mae_vol_annual_pct']:.2f}%",
            f"{m['rmse_vol_annual_pct']:.2f}%",
            f"{m['dm_stat_vs_har']:+.3f}",
            f"{m['dm_pval_vs_har']:.3f}",
        )
    console.print(table_ml)

    # Save Markdown Report
    md_ml = [
        "# Phase 4: Machine Learning vs. Econometrics Evaluation Results",
        "",
        "Evaluation on the validation period (`2020-01-01` to `2021-12-31`, 498 trading sessions).",
        "",
        "| Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) | Vol RMSE (% ann) | DM Stat vs HAR | DM p-value |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in ml_metrics_list:
        md_ml.append(
            f"| **{m['model']}** | {m['qlike']:.4f} | {m['mse_var'] * 1e6:.2f} | "
            f"{m['mae_vol_annual_pct']:.2f}% | {m['rmse_vol_annual_pct']:.2f}% | "
            f"{m['dm_stat_vs_har']:+.3f} | {m['dm_pval_vs_har']:.4f} |"
        )
    with open(rep_tables / "phase4_ml_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_ml))

    # Save predictions
    df_preds = pd.DataFrame(ml_preds, index=X_val_scaled.index)
    df_preds["true_rv_5d"] = target_var_val
    df_preds.to_parquet(runs_path / "ml_validation_preds.parquet")

    # -------------------------------------------------------------
    # 4. Feature Importance Visualization (LightGBM)
    # -------------------------------------------------------------
    console.print("[bold green]Generating Feature Importance Chart...[/bold green]")
    lgb_model = ml_models["LightGBM (Full Features)"]
    importances = lgb_model.get_params()["feature_importances"]
    sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
    top_feats = [x[0] for x in sorted_importances]
    top_scores = [x[1] for x in sorted_importances]

    plt.figure(figsize=(10, 6), dpi=150)
    plt.barh(top_feats[::-1], top_scores[::-1], color="#1f77b4")
    plt.title("Top 15 Most Important Features in LightGBM Volatility Model")
    plt.xlabel("Split Feature Importance")
    plt.tight_layout()
    plt.savefig(rep_figures / "feature_importance.png")
    plt.close()

    # -------------------------------------------------------------
    # 5. ML vs Econometrics Forecast Comparison Chart
    # -------------------------------------------------------------
    console.print("[bold green]Generating ML vs Econometrics Comparison Chart...[/bold green]")
    ann_factor = np.sqrt(252.0 / 5.0) * 100.0
    plt.figure(figsize=(12, 5.5), dpi=150)
    plt.plot(
        X_val_scaled.index,
        np.sqrt(target_var_val) * ann_factor,
        label="True Realised Vol (5d)",
        color="black",
        linewidth=1.2,
        alpha=0.7,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(har_preds) * ann_factor,
        label="HAR-RV (Baseline)",
        color="#1f77b4",
        linestyle="--",
        linewidth=1.0,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(ml_preds["LightGBM (Full Features)"]) * ann_factor,
        label="LightGBM (Full Features)",
        color="#2ca02c",
        linewidth=1.1,
    )
    plt.plot(
        X_val_scaled.index,
        np.sqrt(ml_preds["Ridge (alpha=1.0)"]) * ann_factor,
        label="Ridge Regression",
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.0,
    )
    plt.title("Out-of-Sample Volatility Forecasts: ML vs Econometrics (2020–2021 COVID Shock)")
    plt.ylabel("Annualised Volatility (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rep_figures / "ml_vs_econometrics.png")
    plt.close()

    console.print(
        f"[bold cyan]Ablation report saved to {rep_tables / 'phase4_h1_ablation.md'}[/bold cyan]"
    )
    console.print(
        f"[bold cyan]ML results report saved to {rep_tables / 'phase4_ml_results.md'}[/bold cyan]"
    )
    console.print(f"[bold cyan]Figures saved to {rep_figures}[/bold cyan]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 ML experiments.")
    parser.add_argument("--processed", default="data/processed", help="Path to processed data")
    parser.add_argument("--reports", default="reports", help="Path to reports directory")
    args = parser.parse_args()

    run_experiments(processed_dir=args.processed, reports_dir=args.reports)
