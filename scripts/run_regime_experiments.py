"""Pipeline script to execute Phase 6 Regime Analysis and test Hypothesis H5."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from indiafints.regimes.detector import RegimeDetector
from indiafints.regimes.evaluation import evaluate_regimes

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def run_regime_analysis(
    processed_dir: str = "data/processed",
    runs_dir: str = "runs",
    reports_dir: str = "reports",
) -> None:
    proc_path = Path(processed_dir)
    runs_path = Path(runs_dir)
    rep_path = Path(reports_dir)

    rep_tables = rep_path / "tables"
    rep_figures = rep_path / "figures"
    for d in [rep_tables, rep_figures]:
        d.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold green]Loading training features for ex-ante regime calibration...[/bold green]"
    )
    X_train_raw = pd.read_parquet(proc_path / "train_features_raw.parquet")
    X_val_raw = pd.read_parquet(proc_path / "validation_features_raw.parquet")
    y_val = pd.read_parquet(proc_path / "validation_targets.parquet")

    # 1. Fit RegimeDetector strictly on training India VIX
    train_vix = X_train_raw["cross_vix_level"]
    train_dd = X_train_raw["vol_drawdown_20d"]

    detector = RegimeDetector(q_low=0.333, q_high=0.667, dd_threshold=-0.10)
    detector.fit(train_vix, train_dd)
    params = detector.get_params()

    console.print(
        f"Calibrated Ex-Ante Thresholds (from 2008–2019 train): "
        f"Calm < [cyan]{params['vix_low_threshold']:.2f}[/cyan] VIX, "
        f"Normal < [yellow]{params['vix_high_threshold']:.2f}[/yellow] VIX, "
        f"Turbulent >= [red]{params['vix_high_threshold']:.2f}[/red] VIX"
    )

    # 2. Classify validation period
    val_vix = X_val_raw["cross_vix_level"]
    val_dd = X_val_raw["vol_drawdown_20d"]
    regimes_val = detector.classify(val_vix, val_dd)

    regime_counts = regimes_val.value_counts()
    console.print(f"Validation Regime Breakdown: {dict(regime_counts)}")

    # 3. Load Out-of-Sample Predictions from Phases 3, 4, 5
    console.print(
        "[bold green]Loading out-of-sample predictions across all model classes...[/bold green]"
    )
    base_preds = pd.read_parquet(runs_path / "baselines_validation_preds.parquet")
    ml_preds = pd.read_parquet(runs_path / "ml_validation_preds.parquet")
    deep_preds = pd.read_parquet(runs_path / "deep_validation_preds.parquet")

    all_models: dict[str, np.ndarray] = {
        # Econometric baselines
        "HAR-RV (Variance)": base_preds["HAR-RV (Variance)"].values,
        "Log-HAR (Smearing)": base_preds["Log-HAR (Smearing)"].values,
        "GARCH(1,1)-t": base_preds["GARCH(1,1)-t"].values,
        "EGARCH(1,1)-t": base_preds["EGARCH(1,1)-t"].values,
        # Feature-based ML
        "Ridge": ml_preds["Ridge (alpha=1.0)"].values,
        "Lasso": ml_preds["Lasso (alpha=0.01)"].values,
        "ElasticNet": ml_preds["ElasticNet (alpha=0.01)"].values,
        "Random Forest": ml_preds["Random Forest (N=200)"].values,
        "LightGBM": ml_preds["LightGBM (Full Features)"].values,
        # Deep sequence
        "LSTM": deep_preds["LSTM (2-layer, H=48)"].values,
        "PatchTST": deep_preds["PatchTST (Channel-Indep)"].values,
        "iTransformer": deep_preds["iTransformer (Variate-Attn)"].values,
    }

    target_var_val = y_val["target_rv_5d"]

    # 4. Conditional Regime Evaluation
    eval_res = evaluate_regimes(all_models, target_var_val, regimes_val)

    # Display results per regime
    for reg, metric_list in eval_res["regime_metrics"].items():
        table = Table(
            title=f"Model Performance in {reg.upper()} Regime (N={metric_list[0]['sample_size']})"
        )
        table.add_column("Rank", style="white")
        table.add_column("Model Architecture", style="cyan")
        table.add_column("QLIKE", style="magenta")
        table.add_column("MSE (x10^-6)", style="yellow")
        table.add_column("Vol MAE (%)", style="green")

        for idx, m in enumerate(metric_list, 1):
            table.add_row(
                f"#{idx}",
                m["model"],
                f"{m['qlike']:.4f}",
                f"{m['mse_var'] * 1e6:.2f}",
                f"{m['mae_vol_annual_pct']:.2f}%",
            )
        console.print(table)

    # 5. Formal Test of Hypothesis H5
    rank_corr = eval_res["rank_correlations"]["calm_vs_turbulent"]
    rho = rank_corr["spearman_rho"]
    pval = rank_corr["p_value"]
    h5_supported = eval_res["h5_supported"]

    console.print(
        f"[bold]Hypothesis H5 Rank Correlation[/bold] (Calm vs Turbulent): "
        f"Spearman rho = [cyan]{rho:+.3f}[/cyan] (p-value = {pval:.4f}) -> "
        f"{'[green]SUPPORTED (Rankings change across regimes)[/green]' if h5_supported else '[red]FALSIFIED[/red]'}"
    )

    # 6. Save Markdown Report Table
    md = [
        "# Phase 6: Market Regime Analysis & Conditional Evaluation",
        "",
        "Testing Pre-Registered Hypothesis H5: *Relative model rankings change across ex-ante market regimes.*",
        "",
        "**Ex-Ante Thresholds (fit on 2008–2019 train)**:",
        f"- Calm: VIX < {params['vix_low_threshold']:.2f} ({regime_counts.get('calm', 0)} sessions)",
        f"- Normal: {params['vix_low_threshold']:.2f} <= VIX < {params['vix_high_threshold']:.2f} ({regime_counts.get('normal', 0)} sessions)",
        f"- Turbulent: VIX >= {params['vix_high_threshold']:.2f} or Drawdown < -10% ({regime_counts.get('turbulent', 0)} sessions)",
        "",
    ]

    for reg, metric_list in eval_res["regime_metrics"].items():
        md.append(f"### {reg.capitalize()} Regime (N = {metric_list[0]['sample_size']})")
        md.append("| Rank | Model Architecture | QLIKE Loss | MSE (x10^-6) | Vol MAE (% ann) |")
        md.append("|---|---|---|---|---|")
        for idx, m in enumerate(metric_list, 1):
            md.append(
                f"| #{idx} | **{m['model']}** | {m['qlike']:.4f} | {m['mse_var'] * 1e6:.2f} | {m['mae_vol_annual_pct']:.2f}% |"
            )
        md.append("")

    md.append("## Hypothesis H5 Decision")
    md.append(
        f"- **Spearman Rank Correlation between Calm and Turbulent**: `rho = {rho:+.3f}` (p-value = `{pval:.4f}`)."
    )
    if h5_supported:
        md.append(
            "- **Verdict**: **SUPPORTED**. Relative model performance alters substantially across market regimes. "
            "Parsimonious and linear models behave differently in calm periods compared to non-linear tree ensembles and deep sequence models during acute turbulence."
        )
    else:
        md.append(
            "- **Verdict**: **FALSIFIED**. Model rank order remains largely invariant across regimes."
        )

    with open(rep_tables / "phase6_regime_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # 7. Visualization: Rank Flow across Regimes
    models_list = list(all_models.keys())
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    reg_names = ["calm", "normal", "turbulent"]
    colors = plt.cm.tab20(np.linspace(0, 1, len(models_list)))

    for m_idx, model_name in enumerate(models_list):
        ranks = []
        for reg in reg_names:
            if reg in eval_res["regime_rankings"]:
                ranks.append(eval_res["regime_rankings"][reg].index(model_name) + 1)
            else:
                ranks.append(np.nan)
        ax.plot(
            ["Calm", "Normal", "Turbulent"],
            ranks,
            marker="o",
            linewidth=1.8,
            label=model_name,
            color=colors[m_idx],
        )

    ax.invert_yaxis()  # Rank 1 at the top!
    ax.set_ylabel("QLIKE Rank (1 = Best)")
    ax.set_title("Model Ranking Inversion Across Ex-Ante Market Regimes (Testing H5)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0)
    plt.tight_layout()
    plt.savefig(rep_figures / "regime_conditional_rankings.png")
    plt.close()

    console.print(
        f"[bold cyan]Regime report saved to {rep_tables / 'phase6_regime_results.md'}[/bold cyan]"
    )
    console.print(
        f"[bold cyan]Plot saved to {rep_figures / 'regime_conditional_rankings.png'}[/bold cyan]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 6 Regime Analysis.")
    parser.add_argument("--processed", default="data/processed", help="Path to processed data")
    parser.add_argument("--runs", default="runs", help="Path to runs directory")
    parser.add_argument("--reports", default="reports", help="Path to reports directory")
    args = parser.parse_args()

    run_regime_analysis(processed_dir=args.processed, runs_dir=args.runs, reports_dir=args.reports)
