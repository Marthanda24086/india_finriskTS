"""Pipeline script to download, validate, align, and generate EDA for Phase 1."""

import argparse
import logging
from pathlib import Path

import pandas as pd
from rich.console import Console

from indiafints.data.alignment import align_and_clean
from indiafints.data.preprocessing import compute_log_returns, load_yaml_config
from indiafints.data.providers import YahooProvider
from indiafints.data.validation import DataValidator
from indiafints.visualisation.eda import (
    plot_acf_pacf,
    plot_correlation_heatmap,
    plot_price_and_returns,
    plot_return_distribution,
    plot_rolling_volatility,
    plot_vix_vs_realised_vol,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def run_pipeline(config_path: str = "configs/data.yaml") -> None:
    cfg = load_yaml_config(config_path)

    raw_dir = Path(cfg["provider"]["raw_dir"])
    interim_dir = Path(cfg["provider"]["interim_dir"])
    reports_dir = Path("reports/tables")
    figures_dir = Path("reports/figures")

    for d in [raw_dir, interim_dir, reports_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    start_date = cfg["date_range"]["start"]
    end_date = cfg["date_range"]["end"]

    provider = YahooProvider(raw_dir=raw_dir)
    validator = DataValidator(
        max_stale_days=cfg["validation"]["max_stale_days"],
        extreme_return_threshold=cfg["validation"]["extreme_return_threshold"],
        calendar_gap_days=cfg["validation"]["calendar_gap_days"],
        zero_volume_allowed=cfg["validation"]["zero_volume_allowed"],
    )

    console.print("[bold green]Downloading Primary Target (NIFTY 50)...[/bold green]")
    target_info = cfg["instruments"]["target"]
    target_df = provider.fetch(target_info["yahoo_ticker"], start=start_date, end=end_date)

    reports = []
    target_report = validator.validate(target_df, ticker=target_info["name"])
    reports.append(target_report)

    covariates_dfs: dict[str, pd.DataFrame] = {}
    for cov in cfg["instruments"]["covariates"]:
        console.print(f"[bold green]Downloading Covariate ({cov['name']})...[/bold green]")
        cov_df = provider.fetch(cov["yahoo_ticker"], start=start_date, end=end_date)
        cov_rep = validator.validate(cov_df, ticker=cov["name"])
        reports.append(cov_rep)
        covariates_dfs[cov["symbol"]] = cov_df

    # Write Data Quality Report
    quality_md_path = reports_dir / "data_quality.md"
    with open(quality_md_path, "w", encoding="utf-8") as f:
        f.write("# Data Quality & Validation Report\n\n")
        f.write(
            f"Generated from live data downloaded on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S UTC')}.\n\n"
        )
        for r in reports:
            f.write(r.to_markdown())
            f.write("\n\n---\n\n")
    console.print(f"[bold cyan]Data quality report written to {quality_md_path}[/bold cyan]")

    # Align Data
    console.print("[bold green]Aligning series to NIFTY 50 calendar...[/bold green]")
    aligned_df = align_and_clean(
        target_df=target_df,
        covariates=covariates_dfs,
        max_ffill_days=cfg["missing_data_policy"]["levels_max_ffill_days"],
    )

    aligned_path = interim_dir / "aligned_daily.parquet"
    aligned_df.to_parquet(aligned_path)
    console.print(
        f"[bold cyan]Aligned data saved to {aligned_path} ({len(aligned_df)} rows)[/bold cyan]"
    )

    # Generate EDA Figures
    console.print("[bold green]Generating EDA figures...[/bold green]")
    nifty_close = aligned_df["target_close"]
    nifty_ret = compute_log_returns(nifty_close)

    plot_price_and_returns(
        df=aligned_df,
        close_col="target_close",
        ticker="NIFTY 50",
        output_path=figures_dir / "nifty50_price_and_returns.png",
    )

    plot_rolling_volatility(
        returns=nifty_ret,
        window=21,
        ticker="NIFTY 50",
        output_path=figures_dir / "nifty50_rolling_21d_vol.png",
    )

    if "indiavix_close" in aligned_df.columns:
        plot_vix_vs_realised_vol(
            vix=aligned_df["indiavix_close"],
            returns=nifty_ret,
            output_path=figures_dir / "vix_vs_realised_vol.png",
        )

    plot_return_distribution(
        returns=nifty_ret,
        ticker="NIFTY 50",
        output_path=figures_dir / "nifty50_return_distribution.png",
    )

    # Returns correlation
    ret_cols = {"NIFTY 50": nifty_ret}
    if "banknifty_close" in aligned_df.columns:
        ret_cols["NIFTY Bank"] = compute_log_returns(aligned_df["banknifty_close"])
    if "indiavix_close" in aligned_df.columns:
        ret_cols["India VIX Changes"] = aligned_df["indiavix_close"].diff()

    ret_df = pd.DataFrame(ret_cols).dropna()
    plot_correlation_heatmap(
        df=ret_df,
        title="Cross-Asset Returns & VIX Changes Correlation",
        output_path=figures_dir / "cross_asset_correlation.png",
    )

    plot_acf_pacf(
        returns=nifty_ret,
        lags=40,
        output_path=figures_dir / "nifty50_acf_stylised_facts.png",
    )

    console.print("[bold green]Phase 1 Data pipeline completed successfully![/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and validate market data.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data config YAML")
    args = parser.parse_args()
    run_pipeline(args.config)
