"""Calendar alignment and missing data handling according to time-safety rules."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def align_and_clean(
    target_df: pd.DataFrame,
    covariates: dict[str, pd.DataFrame],
    max_ffill_days: int = 3,
) -> pd.DataFrame:
    """Aligns multiple instruments to the primary target trading calendar.

    Policy:
    - Primary calendar is strictly determined by target_df (NIFTY 50 trading days).
    - Returns are NEVER forward-filled.
    - Secondary levels (e.g. VIX, Bank Nifty) may be forward-filled up to max_ffill_days,
      and flagged with an explicit `_is_stale` boolean indicator.
    - Backfill is strictly prohibited (preserves Rule R4 time safety).
    """
    if target_df.empty:
        raise ValueError("Target DataFrame cannot be empty for calendar alignment.")

    # Base index
    base_index = target_df.index.sort_values().drop_duplicates()
    aligned = pd.DataFrame(index=base_index)
    aligned.index.name = "Date"

    # Add target columns with prefix
    for col in target_df.columns:
        aligned[f"target_{col.lower()}"] = target_df.loc[base_index, col]

    # Process covariates
    for name, cov_df in covariates.items():
        if cov_df.empty:
            logger.warning("Covariate %s is empty; skipping", name)
            continue

        clean_cov = cov_df.sort_index().loc[~cov_df.index.duplicated(keep="last")]

        for col in clean_cov.columns:
            col_name = f"{name.lower()}_{col.lower()}"
            reindexed_series = clean_cov[col].reindex(base_index)

            # Check if this is a level column (Open, High, Low, Close)
            if col.lower() in ["open", "high", "low", "close"]:
                # Forward-fill up to max_ffill_days
                ffilled_series = reindexed_series.ffill(limit=max_ffill_days)
                # Mark staleness
                is_stale = reindexed_series.isna() & ffilled_series.notna()

                aligned[col_name] = ffilled_series
                aligned[f"{col_name}_is_stale"] = is_stale
            else:
                # Volume or returns: no forward fill
                aligned[col_name] = reindexed_series

    return aligned
