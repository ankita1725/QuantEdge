"""Non-mutating preprocessing and missing-data cleaning pipeline.

Follows ``docs/methodology.md`` Section 11:
  - Duplicate dates: keep last occurrence (reported).
  - Missing prices: forward-fill a contiguous NaN run in an asset ONLY if the
    **entire** run has length ``<= MAX_FFILL_DAYS`` and has a prior valid value.
    Runs longer than ``MAX_FFILL_DAYS`` are left completely NaN so their rows
    are dropped after aligning the selected assets.
  - Never fill missing returns with 0.
  - Never mutate caller DataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import pandas as pd

import config
from core._dates import parse_dates

_MAX_DROPPED_DATES_LOG = 50


@dataclass
class CleaningSummary:
    """Audit trail produced by :func:`clean_prices`.

    Attributes:
        original_rows: Row count before cleaning.
        final_rows: Row count after cleaning.
        unparseable_dates_removed: Rows dropped due to ``NaT`` / bad dates.
        duplicate_dates_removed: Rows dropped by keeping the last duplicate date.
        cells_forward_filled: Total price cells filled via run-capped forward-fill.
        cells_filled_by_asset: Per-asset count of forward-filled cells.
        gaps_filled: Count of contiguous NaN runs fully filled (length <= limit).
        gaps_left_unfilled: Count of contiguous NaN runs left completely NaN
            (length > limit or no prior valid value).
        nan_rows_dropped: Rows dropped after forward-fill because of remaining NaNs.
        dropped_row_dates: ISO date strings of rows dropped due to remaining NaNs
            (capped at 50 entries).
        rows_dropped: Total rows removed (``original_rows - final_rows``).
        sorted_dates: ``True`` if the index had to be sorted.
        tz_converted_to_naive: ``True`` if a timezone-aware index was stripped.
        note: Important caveat explaining multi-day return spans when rows are dropped.
    """

    original_rows: int = 0
    final_rows: int = 0
    unparseable_dates_removed: int = 0
    duplicate_dates_removed: int = 0
    cells_forward_filled: int = 0
    cells_filled_by_asset: dict[str, int] = field(default_factory=dict)
    gaps_filled: int = 0
    gaps_left_unfilled: int = 0
    nan_rows_dropped: int = 0
    dropped_row_dates: list[str] = field(default_factory=list)
    rows_dropped: int = 0
    sorted_dates: bool = False
    tz_converted_to_naive: bool = False
    note: str = ""

    def summary(self) -> str:
        """Return a readable summary of all cleaning actions."""
        base = (
            f"CleaningSummary: {self.original_rows} -> {self.final_rows} rows "
            f"(dropped={self.rows_dropped}: "
            f"unparseable={self.unparseable_dates_removed}, "
            f"duplicates={self.duplicate_dates_removed}, "
            f"nan_rows={self.nan_rows_dropped}); "
            f"gaps_filled={self.gaps_filled}, "
            f"gaps_left_unfilled={self.gaps_left_unfilled}, "
            f"cells_ffilled={self.cells_forward_filled} "
            f"({self.cells_filled_by_asset}); "
            f"sorted={self.sorted_dates}, tz_stripped={self.tz_converted_to_naive}"
        )
        if self.note:
            return f"{base}\n  Note: {self.note}"
        return base


def _fill_short_na_runs(
    series: pd.Series,
    max_ffill_days: int,
) -> tuple[pd.Series, int, int, int]:
    """Forward-fill contiguous NaN runs ONLY when full run length <= limit.

    Runs with no prior valid observation or longer than ``max_ffill_days`` are
    left entirely ``NaN``.

    Returns:
        Tuple of ``(result_series, cells_filled, gaps_filled, gaps_left_unfilled)``.
    """
    out = series.copy()
    is_na = out.isna().to_numpy()
    n = len(is_na)

    cells_filled = 0
    gaps_filled = 0
    gaps_left_unfilled = 0

    i = 0
    while i < n:
        if not is_na[i]:
            i += 1
            continue

        run_start = i
        while i < n and is_na[i]:
            i += 1
        run_end = i  # exclusive
        run_len = run_end - run_start

        has_prior_value = run_start > 0 and not pd.isna(out.iloc[run_start - 1])
        is_trailing = run_end == n
        if has_prior_value and not is_trailing and run_len <= max_ffill_days:
            out.iloc[run_start:run_end] = out.iloc[run_start - 1]
            cells_filled += run_len
            gaps_filled += 1
        else:
            gaps_left_unfilled += 1

    return out, cells_filled, gaps_filled, gaps_left_unfilled


def clean_prices(
    prices: pd.DataFrame,
    assets: Sequence[str] | None = None,
    max_ffill_days: int = config.MAX_FFILL_DAYS,
    date_format: str | None = None,
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Clean and align a wide-format price DataFrame without mutating input.

    Steps applied in order:
      1. Copy input and optionally subset to ``assets``.
      2. Ensure all selected columns are numeric.
      3. Parse date index via shared :func:`core._dates.parse_dates`, convert
         tz-aware indices to tz-naive, and drop ``NaT`` rows.
      4. Stable-sort by date ascending (preserving input order for ties), then
         remove duplicate dates keeping the **last** occurrence.
      5. For each asset, forward-fill a contiguous ``NaN`` run ONLY when the
         entire run is ``<= max_ffill_days`` long and has a prior valid value;
         leave longer runs completely ``NaN``.
      6. Drop any remaining rows containing ``NaN`` across the selected assets.

    Args:
        prices: Wide-format price DataFrame indexed by Date.
        assets: Optional subset of asset columns to retain and align.
        max_ffill_days: Maximum length of a contiguous missing run eligible to
            be forward-filled (defaults to ``config.MAX_FFILL_DAYS`` = 3).
        date_format: Optional explicit ``strftime`` format for non-datetime indices.

    Returns:
        Tuple of ``(cleaned_prices, cleaning_summary)``.

    Raises:
        ValueError: If ``max_ffill_days < 0``, requested assets are missing, or
            any selected price column is non-numeric.
    """
    if max_ffill_days < 0:
        raise ValueError(f"max_ffill_days must be >= 0, got {max_ffill_days}.")

    if assets is not None:
        asset_list = list(assets)
        missing = [a for a in asset_list if a not in prices.columns]
        if missing:
            raise ValueError(f"Requested asset column(s) not found: {missing}.")
        df = prices[asset_list].copy()
    else:
        df = prices.copy()

    non_numeric = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"Cannot clean non-numeric price column(s): {non_numeric}. "
            "Validate and fix column types first."
        )

    summary = CleaningSummary(original_rows=int(len(df)))

    # Parse date index and strip timezone if needed (shared helper)
    parsed_idx, nat_count, was_tz_aware, _ = parse_dates(
        df.index, date_format=date_format
    )
    summary.tz_converted_to_naive = was_tz_aware
    df.index = parsed_idx

    # Drop unparseable NaT dates
    summary.unparseable_dates_removed = nat_count
    if nat_count > 0:
        df = df.loc[~df.index.isna()]

    # Sort ascending (stable so duplicate "last" reflects original row order)
    if len(df.index) > 1 and not df.index.is_monotonic_increasing:
        df = df.sort_index(kind="mergesort")
        summary.sorted_dates = True

    # Deduplicate keeping last occurrence
    dup_mask = df.index.duplicated(keep="last")
    summary.duplicate_dates_removed = int(dup_mask.sum())
    if summary.duplicate_dates_removed > 0:
        df = df.loc[~dup_mask]

    # Run-length capped forward-fill per asset
    filled_by_asset: dict[str, int] = {}
    total_gaps_filled = 0
    total_gaps_unfilled = 0
    for col in df.columns:
        filled_col, n_cells, n_filled, n_unfilled = _fill_short_na_runs(
            df[col], max_ffill_days
        )
        df[col] = filled_col
        filled_by_asset[str(col)] = n_cells
        total_gaps_filled += n_filled
        total_gaps_unfilled += n_unfilled

    summary.cells_filled_by_asset = filled_by_asset
    summary.cells_forward_filled = int(sum(filled_by_asset.values()))
    summary.gaps_filled = total_gaps_filled
    summary.gaps_left_unfilled = total_gaps_unfilled

    # Drop any remaining rows with NaN across selected assets
    na_row_mask = df.isna().any(axis=1)
    dropped_dates = df.index[na_row_mask]
    summary.nan_rows_dropped = int(len(dropped_dates))
    summary.dropped_row_dates = [
        str(pd.Timestamp(dt).date()) for dt in dropped_dates[:_MAX_DROPPED_DATES_LOG]
    ]
    df = df.loc[~na_row_mask]

    df.index.name = "Date"
    summary.final_rows = int(len(df))
    summary.rows_dropped = summary.original_rows - summary.final_rows
    if summary.nan_rows_dropped > 0 or summary.unparseable_dates_removed > 0:
        summary.note = (
            "Returns immediately following a dropped row span more than one trading day."
        )

    return df, summary
