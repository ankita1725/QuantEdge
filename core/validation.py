"""Structured validation checks for historical price DataFrames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

import config
from core._dates import parse_dates


@dataclass
class ValidationReport:
    """Structured result of validating a price DataFrame.

    Attributes:
        errors: Blocking data-integrity problems.
        warnings: Non-blocking quality alerts (never raise on warnings).
        counts: Machine-readable diagnostic counts and per-asset breakdowns.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when no blocking errors were recorded."""
        return len(self.errors) == 0

    def summary(self) -> str:
        """Render a concise human-readable report."""
        status = "VALID" if self.is_valid else "INVALID"
        lines = [
            f"ValidationReport: {status} "
            f"({len(self.errors)} error(s), {len(self.warnings)} warning(s))",
            f"  Rows: {self.counts.get('n_rows', 0)}, "
            f"Valid unique dates: {self.counts.get('n_valid_unique_dates', 0)}, "
            f"Assets: {self.counts.get('n_assets', 0)}",
        ]
        if self.errors:
            lines.append("  Errors:")
            for msg in self.errors:
                lines.append(f"    - [ERROR] {msg}")
        if self.warnings:
            lines.append("  Warnings:")
            for msg in self.warnings:
                lines.append(f"    - [WARN] {msg}")
        return "\n".join(lines)


def _longest_consecutive_na(series: pd.Series) -> int:
    """Return the length of the longest contiguous run of NaN values."""
    is_na = series.isna().to_numpy()
    if not is_na.any():
        return 0
    max_run = 0
    current = 0
    for flag in is_na:
        if flag:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def validate_prices(
    prices: pd.DataFrame,
    expected_assets: Sequence[str] | None = None,
    min_obs_load: int = config.MIN_OBSERVATIONS_LOAD,
    min_obs_risk: int = config.MIN_OBSERVATIONS_RISK,
    suspicious_return_threshold: float = config.SUSPICIOUS_RETURN_THRESHOLD,
    date_format: str | None = None,
    date_format_inferred: str | None = None,
) -> ValidationReport:
    """Validate a wide-format price DataFrame against QuantEdge data rules.

    Never raises on warnings or errors; all findings are returned inside a
    :class:`ValidationReport`.

    Checks performed:
      - Input type check (``None`` or non-DataFrame is an error).
      - Non-empty frame and asset columns.
      - Missing requested asset columns (error).
      - Non-numeric price columns (error).
      - Unparseable or incorrectly formatted dates via shared
        :func:`core._dates.parse_dates` (error).
      - Inferred non-ISO date format (warning).
      - Timezone-aware date index (warning).
      - Duplicate dates (warning).
      - Non-monotonic (unsorted) dates (warning).
      - Missing prices: per-asset counts and longest gap (warning).
      - Zero or negative prices (error).
      - Insufficient observations: ``< min_obs_load`` (error),
        ``< min_obs_risk`` (warning).
      - Suspicious single-day moves ``|return| > suspicious_return_threshold`` (warning).

    Args:
        prices: Wide-format price DataFrame indexed by Date.
        expected_assets: Optional sequence of required ticker column names.
        min_obs_load: Minimum valid unique date rows required to load.
        min_obs_risk: Minimum valid unique date rows recommended for risk metrics.
        suspicious_return_threshold: Absolute daily simple return threshold
            above which moves are flagged (default 0.40 = 40%).
        date_format: Optional explicit ``strftime`` format when parsing non-datetime indices.
        date_format_inferred: Optional inferred format reported by a loader.

    Returns:
        Structured :class:`ValidationReport`.
    """
    report = ValidationReport()

    # Guard against None or non-DataFrame BEFORE touching len(prices) or prices.shape
    if prices is None or not isinstance(prices, pd.DataFrame):
        report.counts = {
            "n_rows": 0,
            "n_assets": 0,
            "n_valid_unique_dates": 0,
        }
        report.errors.append("Input prices must be a pandas DataFrame.")
        return report

    counts: dict[str, Any] = {
        "n_rows": int(len(prices)),
        "n_assets": int(prices.shape[1]),
        "n_valid_unique_dates": 0,
        "unparseable_dates": 0,
        "duplicate_dates": 0,
        "non_monotonic_dates": False,
        "tz_aware_index": False,
        "date_format_inferred": None,
        "missing_assets": [],
        "non_numeric_columns": [],
        "missing_prices": {},
        "longest_gap": {},
        "non_positive_prices": {},
        "suspicious_moves": [],
    }
    report.counts = counts

    if prices.shape[1] == 0:
        report.errors.append("Price DataFrame contains no asset columns.")
        return report

    # 1. Requested asset columns check
    if expected_assets is not None:
        missing_assets = [a for a in expected_assets if a not in prices.columns]
        counts["missing_assets"] = missing_assets
        if missing_assets:
            report.errors.append(
                f"Missing requested asset column(s): {missing_assets}."
            )

    # 2. Index date parsing & ordering checks (shared helper)
    parsed_idx, unparseable_count, was_tz_aware, inferred_from_index = parse_dates(
        prices.index, date_format=date_format
    )
    inferred_fmt = (
        date_format_inferred
        or inferred_from_index
        or prices.attrs.get("date_format_inferred")
    )
    counts["unparseable_dates"] = unparseable_count
    counts["tz_aware_index"] = was_tz_aware
    counts["date_format_inferred"] = inferred_fmt

    if unparseable_count > 0:
        report.errors.append(
            f"Found {unparseable_count} unparseable or incorrectly formatted date(s)."
        )
    if inferred_fmt is not None:
        report.warnings.append(
            f"Date format was inferred as {inferred_fmt}; pass date_format to confirm."
        )
    if was_tz_aware:
        report.warnings.append(
            "Date index is timezone-aware; methodology requires a tz-naive DatetimeIndex."
        )

    valid_mask = ~parsed_idx.isna()
    valid_dates = parsed_idx[valid_mask]

    duplicate_count = int(valid_dates.duplicated().sum())
    counts["duplicate_dates"] = duplicate_count
    if duplicate_count > 0:
        dup_vals = sorted({str(d.date()) for d in valid_dates[valid_dates.duplicated()]})
        sample = dup_vals[:5]
        suffix = f" (and {len(dup_vals) - 5} more)" if len(dup_vals) > 5 else ""
        report.warnings.append(
            f"Found {duplicate_count} duplicate date row(s): {sample}{suffix}."
        )

    is_non_monotonic = len(valid_dates) > 1 and not valid_dates.is_monotonic_increasing
    counts["non_monotonic_dates"] = is_non_monotonic
    if is_non_monotonic:
        report.warnings.append(
            "Date index is not monotonically increasing (unsorted dates detected)."
        )

    n_valid_unique = int(valid_dates.nunique())
    counts["n_valid_unique_dates"] = n_valid_unique

    # 3. Observation count checks
    if prices.empty or n_valid_unique < min_obs_load:
        report.errors.append(
            f"Insufficient observations: {n_valid_unique} valid unique date(s) "
            f"(minimum required to load is {min_obs_load})."
        )
    elif n_valid_unique < min_obs_risk:
        report.warnings.append(
            f"Limited history for risk metrics: {n_valid_unique} valid unique date(s) "
            f"(recommended minimum is {min_obs_risk})."
        )

    # 4. Non-numeric column check
    non_numeric_cols: list[str] = []
    numeric_cols: list[str] = []
    for col in prices.columns:
        if pd.api.types.is_numeric_dtype(prices[col]):
            numeric_cols.append(col)
        else:
            non_numeric_cols.append(str(col))

    counts["non_numeric_columns"] = non_numeric_cols
    if non_numeric_cols:
        report.errors.append(
            f"Non-numeric price column(s) detected: {non_numeric_cols}."
        )

    # 5. Missing values, non-positive prices, and suspicious returns on numeric columns
    missing_counts: dict[str, int] = {}
    longest_gaps: dict[str, int] = {}
    non_positive_counts: dict[str, int] = {}
    suspicious_moves: list[dict[str, Any]] = []

    if numeric_cols:
        numeric_df = prices[numeric_cols].copy()
        numeric_df.index = parsed_idx

        for col in numeric_cols:
            col_key = str(col)
            series = numeric_df[col]
            n_miss = int(series.isna().sum())
            gap = _longest_consecutive_na(series)
            missing_counts[col_key] = n_miss
            longest_gaps[col_key] = gap

            if n_miss > 0:
                report.warnings.append(
                    f"Asset '{col_key}' has {n_miss} missing price(s) "
                    f"(longest consecutive gap: {gap} row(s))."
                )

            non_pos = int((series.dropna() <= 0).sum())
            non_positive_counts[col_key] = non_pos
            if non_pos > 0:
                report.errors.append(
                    f"Asset '{col_key}' has {non_pos} zero or negative price(s)."
                )

        check_df = numeric_df.loc[valid_mask].sort_index(kind="mergesort")
        check_df = check_df[~check_df.index.duplicated(keep="last")]
        if len(check_df) >= 2:
            positive_only = check_df.where(check_df > 0, np.nan)
            daily_ret = positive_only.pct_change(fill_method=None)
            for col in numeric_cols:
                col_key = str(col)
                flagged = daily_ret[col].dropna()
                flagged = flagged[flagged.abs() > suspicious_return_threshold]
                for dt, ret_val in flagged.items():
                    suspicious_moves.append(
                        {
                            "asset": col_key,
                            "date": str(pd.Timestamp(dt).date()),
                            "return": float(ret_val),
                        }
                    )
                    report.warnings.append(
                        f"Suspicious single-day move for '{col_key}' on "
                        f"{pd.Timestamp(dt).date()}: {ret_val:+.2%} "
                        f"(|return| > {suspicious_return_threshold:.0%}; "
                        "check for unadjusted split or data error)."
                    )

    counts["missing_prices"] = missing_counts
    counts["longest_gap"] = longest_gaps
    counts["non_positive_prices"] = non_positive_counts
    counts["suspicious_moves"] = suspicious_moves

    return report
