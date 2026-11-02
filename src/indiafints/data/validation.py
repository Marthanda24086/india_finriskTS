"""Data validation suite for financial market data."""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationFinding:
    check_name: str
    severity: str  # "ERROR", "WARNING", "INFO"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    ticker: str
    total_rows: int
    start_date: str
    end_date: str
    findings: list[ValidationFinding] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Data is valid if there are zero ERROR-level findings."""
        return not any(f.severity == "ERROR" for f in self.findings)

    def to_markdown(self) -> str:
        """Render findings as a Markdown table."""
        md = [
            f"### Validation Report: {self.ticker}",
            f"- **Date Range**: {self.start_date} to {self.end_date}",
            f"- **Total Rows**: {self.total_rows}",
            f"- **Status**: {'PASSED' if self.is_valid else 'FAILED'}",
            "",
            "| Severity | Check | Description | Details |",
            "|---|---|---|---|",
        ]
        if not self.findings:
            md.append("| INFO | Clean | No anomalies detected | None |")
        else:
            for f in self.findings:
                details_str = ", ".join(f"{k}: {v}" for k, v in f.details.items())
                md.append(f"| {f.severity} | {f.check_name} | {f.message} | {details_str} |")
        return "\n".join(md)


class DataValidator:
    """Validates financial OHLCV time-series integrity according to project contract."""

    def __init__(
        self,
        max_stale_days: int = 3,
        extreme_return_threshold: float = 0.15,
        calendar_gap_days: int = 5,
        zero_volume_allowed: bool = True,
    ) -> None:
        self.max_stale_days = max_stale_days
        self.extreme_return_threshold = extreme_return_threshold
        self.calendar_gap_days = calendar_gap_days
        self.zero_volume_allowed = zero_volume_allowed

    def validate(self, df: pd.DataFrame, ticker: str = "SERIES") -> ValidationReport:
        findings: list[ValidationFinding] = []

        if df.empty:
            findings.append(
                ValidationFinding(
                    check_name="empty_dataframe",
                    severity="ERROR",
                    message="DataFrame is completely empty",
                )
            )
            return ValidationReport(
                ticker=ticker,
                total_rows=0,
                start_date="N/A",
                end_date="N/A",
                findings=findings,
            )

        start_date = str(
            df.index.min().date() if hasattr(df.index.min(), "date") else df.index.min()
        )
        end_date = str(df.index.max().date() if hasattr(df.index.max(), "date") else df.index.max())

        # 1. Duplicate dates check
        dupes = df.index.duplicated().sum()
        if dupes > 0:
            findings.append(
                ValidationFinding(
                    check_name="duplicate_dates",
                    severity="ERROR",
                    message=f"Found {dupes} duplicate date entries in index",
                    details={"duplicates_count": int(dupes)},
                )
            )

        # 2. Monotonic index check
        if not df.index.is_monotonic_increasing:
            findings.append(
                ValidationFinding(
                    check_name="monotonic_index",
                    severity="ERROR",
                    message="Dates are not strictly monotonically increasing",
                )
            )

        # 3. Non-positive prices check
        price_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
        for col in price_cols:
            non_pos = (df[col] <= 0).sum()
            if non_pos > 0:
                findings.append(
                    ValidationFinding(
                        check_name="non_positive_price",
                        severity="ERROR",
                        message=f"Found {non_pos} non-positive values in column {col}",
                        details={"column": col, "count": int(non_pos)},
                    )
                )

        # 4. OHLC consistency check
        if all(col in df.columns for col in ["Open", "High", "Low", "Close"]):
            # Low must be <= Open, Close, High
            violates_low = (
                (df["Low"] > df["Open"] + 1e-6)
                | (df["Low"] > df["Close"] + 1e-6)
                | (df["Low"] > df["High"] + 1e-6)
            )
            violates_high = (df["High"] < df["Open"] - 1e-6) | (df["High"] < df["Close"] - 1e-6)
            ohlc_violations = (violates_low | violates_high).sum()
            if ohlc_violations > 0:
                findings.append(
                    ValidationFinding(
                        check_name="ohlc_consistency",
                        severity="ERROR",
                        message=f"Found {ohlc_violations} rows violating OHLC relationships (e.g. Low > High)",
                        details={"violations": int(ohlc_violations)},
                    )
                )

        # 5. Stale-price runs (>= max_stale_days consecutive identical closes)
        if "Close" in df.columns:
            consecutive_diff = (df["Close"] != df["Close"].shift(1)).astype(int).cumsum()
            run_lengths = df.groupby(consecutive_diff)["Close"].transform("count")
            stale_mask = (run_lengths >= self.max_stale_days) & (
                df["Close"] == df["Close"].shift(1)
            )
            stale_count = stale_mask.sum()
            if stale_count > 0:
                findings.append(
                    ValidationFinding(
                        check_name="stale_price_runs",
                        severity="WARNING",
                        message=f"Detected runs of >= {self.max_stale_days} consecutive identical closes",
                        details={"stale_row_count": int(stale_count)},
                    )
                )

        # 6. Zero or missing volume
        if "Volume" in df.columns:
            zero_vol = (df["Volume"] == 0).sum()
            nan_vol = df["Volume"].isna().sum()
            if (zero_vol > 0 or nan_vol > 0) and not self.zero_volume_allowed:
                findings.append(
                    ValidationFinding(
                        check_name="zero_or_missing_volume",
                        severity="WARNING",
                        message="Missing or zero volume detected",
                        details={"zero_count": int(zero_vol), "nan_count": int(nan_vol)},
                    )
                )
            elif zero_vol > 0 or nan_vol > 0:
                findings.append(
                    ValidationFinding(
                        check_name="zero_or_missing_volume",
                        severity="INFO",
                        message="Zero/missing volume present (normal for market indices)",
                        details={"zero_count": int(zero_vol), "nan_count": int(nan_vol)},
                    )
                )

        # 7. Calendar gaps (excluding normal weekends)
        diff_days = df.index.to_series().diff().dt.days
        gaps = diff_days[diff_days > self.calendar_gap_days]
        if not gaps.empty:
            findings.append(
                ValidationFinding(
                    check_name="calendar_gaps",
                    severity="WARNING",
                    message=f"Found {len(gaps)} calendar gaps larger than {self.calendar_gap_days} days",
                    details={"max_gap_days": int(gaps.max()), "gap_occurrences": len(gaps)},
                )
            )

        # 8. Extreme returns (|r| > threshold)
        if "Close" in df.columns:
            log_ret = np.log(df["Close"] / df["Close"].shift(1))
            extreme_mask = log_ret.abs() > self.extreme_return_threshold
            extreme_count = extreme_mask.sum()
            if extreme_count > 0:
                findings.append(
                    ValidationFinding(
                        check_name="extreme_returns",
                        severity="WARNING",
                        message=f"Found {extreme_count} returns with absolute magnitude > {self.extreme_return_threshold:.0%}",
                        details={
                            "extreme_count": int(extreme_count),
                            "max_abs_return": float(log_ret.abs().max()),
                        },
                    )
                )

        return ValidationReport(
            ticker=ticker,
            total_rows=len(df),
            start_date=start_date,
            end_date=end_date,
            findings=findings,
        )
