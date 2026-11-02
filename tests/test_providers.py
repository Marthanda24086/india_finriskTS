"""Unit tests for DataProvider implementations and manifest tracking."""

import tempfile
from pathlib import Path

from indiafints.data.providers import CsvImportProvider, YahooProvider, compute_sha256


def test_compute_sha256(tmp_path: Path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("IndiaFinTS-Risk Reproducibility", encoding="utf-8")
    hash_val = compute_sha256(test_file)
    assert isinstance(hash_val, str)
    assert len(hash_val) == 64


def test_yahoo_provider_describe():
    provider = YahooProvider(raw_dir=tempfile.gettempdir())
    desc = provider.describe()
    assert desc["name"] == "YahooProvider"
    assert "version" in desc


def test_csv_import_provider(tmp_path: Path):
    # Create sample CSV matching NSE export style
    csv_content = """Date,Open,High,Low,Close,Shares Traded,Turnover (Cr)
01-Jan-2024,21700.0,21750.0,21680.0,21740.0,150000,1200.5
02-Jan-2024,21750.0,21800.0,21710.0,21780.0,160000,1300.2
03-Jan-2024,21780.0,21820.0,21700.0,21720.0,140000,1100.8
"""
    csv_file = tmp_path / "NIFTY50_sample.csv"
    csv_file.write_text(csv_content, encoding="utf-8")

    provider = CsvImportProvider(raw_dir=tmp_path)
    df = provider.fetch("NIFTY50", start="2024-01-01", end="2024-01-03")

    assert not df.empty
    assert len(df) == 3
    assert "Close" in df.columns
    assert df.loc["2024-01-02", "Close"] == 21780.0
