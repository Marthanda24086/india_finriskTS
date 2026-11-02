"""Data provider interfaces and implementations for IndiaFinTS-Risk."""

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


class DataProvider(ABC):
    """Abstract interface for financial data providers."""

    @abstractmethod
    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Fetch historical OHLCV data for a given ticker and date range.

        Returns DataFrame indexed by UTC-normalized or date-only DatetimeIndex with columns:
        Open, High, Low, Close, Volume.
        """
        pass

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return provider metadata and verification information."""
        pass


class YahooProvider(DataProvider):
    """Convenience research adapter wrapping yfinance.

    Note: This is an unofficial research adapter. Real market investigations
    should be cross-checked with official exchange data per Rule R1 & R2.
    """

    def __init__(self, raw_dir: str | Path = "data/raw") -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.raw_dir / "manifest.json"

    def describe(self) -> dict[str, Any]:
        return {
            "name": "YahooProvider",
            "backend": "yfinance",
            "version": yf.__version__,
            "is_official": False,
            "license": "Apache 2.0 (yfinance library wrapper)",
        }

    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Fetch historical data from Yahoo Finance, save to raw immutable store, and log manifest."""
        logger.info("Fetching %s from Yahoo Finance between %s and %s", ticker, start, end)
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        except Exception as e:
            logger.error("Failed to fetch %s from yfinance: %s", ticker, e)
            raise RuntimeError(f"Error downloading {ticker} from Yahoo Finance: {e}") from e

        if df is None or df.empty:
            raise ValueError(f"No data returned for ticker {ticker} in range {start} to {end}")

        # Flatten multi-index columns if returned by modern yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Standardize columns
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(
                    f"Expected column '{col}' missing from downloaded data for {ticker}"
                )

        df = df[required_cols].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df = df.sort_index()

        # Save immutable copy
        safe_ticker = ticker.replace("^", "").replace("=", "_").replace(".", "_")
        filename = f"{safe_ticker}_{start}_{end}.parquet"
        filepath = self.raw_dir / filename
        df.to_parquet(filepath)

        file_hash = compute_sha256(filepath)
        self._update_manifest(
            ticker=ticker,
            filename=filename,
            file_hash=file_hash,
            start=start,
            end=end,
            row_count=len(df),
        )

        return df

    def _update_manifest(
        self,
        ticker: str,
        filename: str,
        file_hash: str,
        start: str,
        end: str,
        row_count: int,
    ) -> None:
        """Record entry in manifest.json."""
        manifest: dict[str, Any] = {}
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}

        manifest[filename] = {
            "ticker": ticker,
            "filename": filename,
            "sha256": file_hash,
            "provider": "YahooProvider",
            "start": start,
            "end": end,
            "rows": row_count,
            "retrieved_at": datetime.now(UTC).isoformat(),
        }

        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


class CsvImportProvider(DataProvider):
    """Loads manually downloaded official exchange CSV files (e.g. from NSE India)."""

    def __init__(self, raw_dir: str | Path = "data/raw") -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.raw_dir / "manifest.json"

    def describe(self) -> dict[str, Any]:
        return {
            "name": "CsvImportProvider",
            "backend": "local_csv",
            "is_official": True,
            "license": "Exchange data terms apply",
        }

    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Load CSV from raw directory matching ticker name pattern."""
        candidates = list(self.raw_dir.glob(f"*{ticker}*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No CSV file found in {self.raw_dir} matching ticker {ticker}")

        csv_path = candidates[0]
        # Ingest CSV handling possible Indian formats (e.g. commas in numbers, DD-Mon-YYYY dates)
        df = pd.read_csv(csv_path)

        # Standardize column naming
        cols_map = {c: c.strip().capitalize() for c in df.columns}
        df = df.rename(columns=cols_map)

        date_col = next((c for c in df.columns if "Date" in c), None)
        if not date_col:
            raise ValueError(f"No Date column found in CSV {csv_path}")

        df["Date"] = pd.to_datetime(df[date_col])
        df = df.set_index("Date").sort_index()

        # Filter date range
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        df = df[(df.index >= start_dt) & (df.index <= end_dt)]

        return df
