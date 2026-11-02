"""Unified feature builder with timing metadata and strict train-only scaler isolation."""

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from indiafints.data.preprocessing import compute_log_returns
from indiafints.features.cross_asset import build_cross_asset_features
from indiafints.features.returns import build_return_features
from indiafints.features.volatility import build_volatility_features
from indiafints.targets.realised_volatility import compute_target_dataset

logger = logging.getLogger(__name__)


@dataclass
class FeatureMetadata:
    feature_name: str
    feature_group: str
    available_at: str = "t_close_1530_IST"
    description: str = ""


class RobustTrainScaler:
    """Robust scaler (median and IQR) fitted strictly on the training partition."""

    def __init__(self) -> None:
        self.medians: pd.Series | None = None
        self.iqrs: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> "RobustTrainScaler":
        self.medians = df.median(axis=0)
        q25 = df.quantile(0.25, axis=0)
        q75 = df.quantile(0.75, axis=0)
        iqr = q75 - q25
        # Guard against zero IQR (constant columns)
        self.iqrs = iqr.replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.medians is None or self.iqrs is None:
            raise ValueError("RobustTrainScaler must be fit before transforming data.")
        return (df - self.medians) / self.iqrs

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class FeatureBuilder:
    """Orchestrates feature extraction, metadata tracking, and strict split partitioning."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.metadata: dict[str, FeatureMetadata] = {}

    def build_raw_features(self, aligned_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extracts all feature matrices and targets from aligned market data.

        Returns:
            (features_df, targets_df)
        """
        target_close = aligned_df["target_close"]
        target_returns = compute_log_returns(target_close)

        # 1. Return features
        ret_cfg = self.config.get("feature_groups", {}).get("returns", {})
        df_ret = build_return_features(
            returns=target_returns,
            lags=ret_cfg.get("lags", [1, 2, 3, 5, 10, 21]),
            cumulative_windows=ret_cfg.get("cumulative_windows", [5, 10, 21]),
        )
        for col in df_ret.columns:
            self.metadata[col] = FeatureMetadata(
                feature_name=col,
                feature_group="returns",
                available_at="t_close_1530_IST",
                description="Past returns and momentum indicators",
            )

        # 2. Volatility features
        vol_cfg = self.config.get("feature_groups", {}).get("volatility", {})
        df_vol = build_volatility_features(
            prices=target_close,
            returns=target_returns,
            high=aligned_df.get("target_high"),
            low=aligned_df.get("target_low"),
            rolling_windows=vol_cfg.get("rolling_windows", [5, 10, 20, 30, 60]),
            ewma_spans=vol_cfg.get("ewma_spans", [10, 20, 60]),
        )
        for col in df_vol.columns:
            self.metadata[col] = FeatureMetadata(
                feature_name=col,
                feature_group="volatility",
                available_at="t_close_1530_IST",
                description="Historical rolling standard deviations and semivariances",
            )

        # 3. Cross-asset features
        roll_vol_20d = df_vol.get("vol_roll_std_20d", target_returns.rolling(20).std())
        df_cross = build_cross_asset_features(
            target_returns=target_returns,
            target_vol_20d=roll_vol_20d,
            aligned_df=aligned_df,
        )
        for col in df_cross.columns:
            self.metadata[col] = FeatureMetadata(
                feature_name=col,
                feature_group="cross_asset",
                available_at="t_close_1530_IST",
                description="Cross-asset interactions with Bank NIFTY and India VIX",
            )

        # Concatenate features
        features_df = pd.concat([df_ret, df_vol, df_cross], axis=1)

        # 4. Target generation
        target_horizon = self.config.get("target", {}).get("horizon_days", 5)
        targets_df = compute_target_dataset(
            df=aligned_df,
            returns=target_returns,
            horizon=target_horizon,
        )

        return features_df, targets_df

    def partition_splits(
        self,
        features_df: pd.DataFrame,
        targets_df: pd.DataFrame,
        split_config: dict[str, Any],
    ) -> dict[str, dict[str, pd.DataFrame]]:
        """Partitions features and targets into train, val, and test splits.

        Scalers are strictly fitted on the train split only!
        """
        train_start = pd.to_datetime(split_config["train"]["start_date"])
        train_end = pd.to_datetime(split_config["train"]["end_date"])

        val_start = pd.to_datetime(split_config["validation"]["start_date"])
        val_end = pd.to_datetime(split_config["validation"]["end_date"])

        test_start = pd.to_datetime(split_config["test"]["start_date"])
        test_end = pd.to_datetime(split_config["test"]["end_date"])

        # Align valid indices (rows where both features and targets are valid)
        # Note: targets have NaNs on the last horizon days (which is mathematically correct!)
        combined = pd.concat([features_df, targets_df], axis=1).dropna()

        X_all = combined[features_df.columns]
        y_all = combined[targets_df.columns]

        X_train = X_all.loc[(X_all.index >= train_start) & (X_all.index <= train_end)]
        y_train = y_all.loc[(y_all.index >= train_start) & (y_all.index <= train_end)]

        X_val = X_all.loc[(X_all.index >= val_start) & (X_all.index <= val_end)]
        y_val = y_all.loc[(y_all.index >= val_start) & (y_all.index <= val_end)]

        X_test = X_all.loc[(X_all.index >= test_start) & (X_all.index <= test_end)]
        y_test = y_all.loc[(y_all.index >= test_start) & (y_all.index <= test_end)]

        # Fit scaler ONLY on train!
        scaler = RobustTrainScaler()
        scaler.fit(X_train)

        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        return {
            "train": {"X_raw": X_train, "X_scaled": X_train_scaled, "y": y_train},
            "validation": {"X_raw": X_val, "X_scaled": X_val_scaled, "y": y_val},
            "test": {"X_raw": X_test, "X_scaled": X_test_scaled, "y": y_test},
        }
