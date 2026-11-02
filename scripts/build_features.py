"""Pipeline script to generate features, targets, and split partitions."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from indiafints.data.preprocessing import load_yaml_config
from indiafints.features.builder import FeatureBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def run_feature_pipeline(
    interim_path: str = "data/interim/aligned_daily.parquet",
    features_cfg_path: str = "configs/features.yaml",
    split_cfg_path: str = "configs/split.yaml",
    output_dir: str = "data/processed",
) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold green]Loading aligned data from {interim_path}...[/bold green]")
    aligned_df = pd.read_parquet(interim_path)

    features_cfg = load_yaml_config(features_cfg_path)
    split_cfg = load_yaml_config(split_cfg_path)

    builder = FeatureBuilder(config=features_cfg)

    console.print("[bold green]Building features and targets...[/bold green]")
    X_raw, y_raw = builder.build_raw_features(aligned_df)

    console.print(
        f"Extracted [cyan]{X_raw.shape[1]}[/cyan] features and [cyan]{y_raw.shape[1]}[/cyan] targets."
    )

    console.print("[bold green]Partitioning splits with strict train-only scaling...[/bold green]")
    splits = builder.partition_splits(X_raw, y_raw, split_config=split_cfg)

    # Save outputs
    for split_name, data_dict in splits.items():
        data_dict["X_raw"].to_parquet(out_path / f"{split_name}_features_raw.parquet")
        data_dict["X_scaled"].to_parquet(out_path / f"{split_name}_features_scaled.parquet")
        data_dict["y"].to_parquet(out_path / f"{split_name}_targets.parquet")

    # Save feature metadata
    metadata_dict = {
        name: {
            "name": meta.feature_name,
            "group": meta.feature_group,
            "available_at": meta.available_at,
            "description": meta.description,
        }
        for name, meta in builder.metadata.items()
    }
    with open(out_path / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_dict, f, indent=2)

    # Display summary table
    table = Table(title="Dataset Partitioning Summary (Phase 2)")
    table.add_column("Partition", style="cyan")
    table.add_column("Start Date", style="green")
    table.add_column("End Date", style="green")
    table.add_column("Row Count", style="magenta")
    table.add_column("Feature Columns", style="yellow")
    table.add_column("Target Columns", style="yellow")

    for split_name, data_dict in splits.items():
        df_x = data_dict["X_raw"]
        df_y = data_dict["y"]
        s_date = str(df_x.index.min().date())
        e_date = str(df_x.index.max().date())
        table.add_row(
            split_name.capitalize(),
            s_date,
            e_date,
            str(len(df_x)),
            str(df_x.shape[1]),
            str(df_y.shape[1]),
        )

    console.print(table)
    console.print(f"[bold green]Processed datasets successfully saved to {out_path}[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build features, targets, and partitions.")
    parser.add_argument(
        "--interim", default="data/interim/aligned_daily.parquet", help="Path to interim parquet"
    )
    parser.add_argument(
        "--features-cfg", default="configs/features.yaml", help="Path to features config"
    )
    parser.add_argument("--split-cfg", default="configs/split.yaml", help="Path to split config")
    parser.add_argument("--output-dir", default="data/processed", help="Path to output directory")
    args = parser.parse_args()

    run_feature_pipeline(
        interim_path=args.interim,
        features_cfg_path=args.features_cfg,
        split_cfg_path=args.split_cfg,
        output_dir=args.output_dir,
    )
