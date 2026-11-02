"""Unit tests for the DataValidator suite with synthetic edge cases."""

import pandas as pd

from indiafints.data.validation import DataValidator


def create_synthetic_ohlcv(dates: list[str], prices: list[float]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": [p * 1.01 for p in prices],
            "Low": [p * 0.99 for p in prices],
            "Close": prices,
            "Volume": [1000] * len(prices),
        },
        index=pd.to_datetime(dates),
    )
    df.index.name = "Date"
    return df


def test_validator_clean_data():
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    prices = [100.0, 101.0, 102.0, 103.0]
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator()
    report = validator.validate(df, ticker="TEST")

    assert report.is_valid
    assert not any(f.severity == "ERROR" for f in report.findings)


def test_validator_duplicate_dates():
    dates = ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-04"]
    prices = [100.0, 101.0, 102.0, 103.0]
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator()
    report = validator.validate(df, ticker="TEST")

    assert not report.is_valid
    assert any(f.check_name == "duplicate_dates" for f in report.findings)


def test_validator_non_monotonic():
    dates = ["2024-01-01", "2024-01-03", "2024-01-02", "2024-01-04"]
    prices = [100.0, 101.0, 102.0, 103.0]
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator()
    report = validator.validate(df, ticker="TEST")

    assert not report.is_valid
    assert any(f.check_name == "monotonic_index" for f in report.findings)


def test_validator_non_positive_price():
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    prices = [100.0, -5.0, 103.0]
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator()
    report = validator.validate(df, ticker="TEST")

    assert not report.is_valid
    assert any(f.check_name == "non_positive_price" for f in report.findings)


def test_validator_ohlc_inconsistency():
    dates = ["2024-01-01", "2024-01-02"]
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0],
            "High": [105.0, 95.0],  # High < Low on second day
            "Low": [95.0, 105.0],
            "Close": [102.0, 100.0],
            "Volume": [1000, 1000],
        },
        index=pd.to_datetime(dates),
    )

    validator = DataValidator()
    report = validator.validate(df, ticker="TEST")

    assert not report.is_valid
    assert any(f.check_name == "ohlc_consistency" for f in report.findings)


def test_validator_stale_runs():
    dates = [f"2024-01-{i:02d}" for i in range(1, 6)]
    prices = [100.0, 100.0, 100.0, 100.0, 101.0]  # 4 consecutive days of 100.0
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator(max_stale_days=3)
    report = validator.validate(df, ticker="TEST")

    assert any(f.check_name == "stale_price_runs" for f in report.findings)


def test_validator_extreme_returns():
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    prices = [100.0, 130.0, 132.0]  # 30% jump
    df = create_synthetic_ohlcv(dates, prices)

    validator = DataValidator(extreme_return_threshold=0.15)
    report = validator.validate(df, ticker="TEST")

    assert any(f.check_name == "extreme_returns" for f in report.findings)
