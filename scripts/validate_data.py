"""Script to re-validate existing raw or interim data files."""

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console

from indiafints.data.preprocessing import load_yaml_config
from indiafints.data.validation import DataValidator

console = Console()


def run_validation(config_path: str = "configs/data.yaml") -> None:
    cfg = load_yaml_config(config_path)
    raw_dir = Path(cfg["provider"]["raw_dir"])

    validator = DataValidator(
        max_stale_days=cfg["validation"]["max_stale_days"],
        extreme_return_threshold=cfg["validation"]["extreme_return_threshold"],
        calendar_gap_days=cfg["validation"]["calendar_gap_days"],
        zero_volume_allowed=cfg["validation"]["zero_volume_allowed"],
    )

    parquet_files = list(raw_dir.glob("*.parquet"))
    if not parquet_files:
        console.print(f"[bold red]No parquet files found in {raw_dir}[/bold red]")
        return

    for p in parquet_files:
        df = pd.read_parquet(p)
        report = validator.validate(df, ticker=p.stem)
        console.print(
            f"[bold]{report.ticker}[/bold]: {'[green]PASSED[/green]' if report.is_valid else '[red]FAILED[/red]'}"
        )
        for finding in report.findings:
            color = (
                "red"
                if finding.severity == "ERROR"
                else "yellow"
                if finding.severity == "WARNING"
                else "cyan"
            )
            console.print(
                f"  [{color}][{finding.severity}][/{color}] {finding.check_name}: {finding.message}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-validate raw data files.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to config")
    args = parser.parse_args()
    run_validation(args.config)
