"""Shared date parsing helper for QuantEdge core modules.

Strict ISO 8601 (``%Y-%m-%d``, optionally with time) is used by default.
If an explicit ``date_format`` is not supplied and ISO parsing matches no valid
entries, a format is inferred and returned so callers can warn the user to
confirm the date format explicitly.
"""

from __future__ import annotations

import pandas as pd
from pandas.tseries.api import guess_datetime_format

_COMMON_NON_ISO_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%d.%m.%Y",
    "%b %d, %Y",
    "%d %b %Y",
)


def _to_naive_index(parsed: pd.Series, name: str | None) -> tuple[pd.DatetimeIndex, bool]:
    """Convert a parsed datetime Series to a timezone-naive DatetimeIndex."""
    was_tz_aware = False
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        was_tz_aware = True
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return pd.DatetimeIndex(parsed, name=name or "Date"), was_tz_aware


def _infer_format(sample_values: list[str]) -> str | None:
    """Best-effort datetime format inference for non-ISO string inputs."""
    if not sample_values:
        return None

    for val in sample_values:
        guessed = guess_datetime_format(val)
        if guessed:
            return guessed

    for fmt in _COMMON_NON_ISO_FORMATS:
        parsed = pd.to_datetime(pd.Series(sample_values, dtype="object"), format=fmt, errors="coerce")
        if parsed.notna().all():
            return fmt

    return None


def parse_dates(
    series_or_index: pd.Series | pd.Index,
    date_format: str | None = None,
) -> tuple[pd.DatetimeIndex, int, bool, str | None]:
    """Parse a Series or Index of dates into a timezone-naive DatetimeIndex.

    Args:
        series_or_index: Input dates as a ``DatetimeIndex``, ``Series``, or
            ``Index`` of strings/timestamps.
        date_format: Optional explicit ``strftime`` format (e.g. ``"%d/%m/%Y"``).
            When omitted, strict ISO 8601 (``%Y-%m-%d``, optionally with time)
            is attempted first; non-ISO formats trigger inference and are
            reported back via ``inferred_format``.

    Returns:
        Tuple of ``(index, n_invalid, was_tz_aware, inferred_format)`` where:
          - ``index`` is a timezone-naive :class:`pandas.DatetimeIndex` named ``"Date"``
            (or preserving the input's existing name if set).
          - ``n_invalid`` is the count of unparseable (``NaT``) entries.
          - ``was_tz_aware`` indicates whether timezone info was stripped.
          - ``inferred_format`` is the inferred ``strftime`` format when a
            non-ISO fallback was used, else ``None``.
    """
    idx_name = getattr(series_or_index, "name", None) or "Date"

    # Already a DatetimeIndex
    if isinstance(series_or_index, pd.DatetimeIndex):
        was_tz_aware = series_or_index.tz is not None
        parsed_idx = (
            series_or_index.tz_convert("UTC").tz_localize(None)
            if was_tz_aware
            else series_or_index.copy()
        )
        parsed_idx.name = idx_name
        return parsed_idx, int(parsed_idx.isna().sum()), was_tz_aware, None

    # Already a datetime-typed Series
    if isinstance(series_or_index, pd.Series) and (
        pd.api.types.is_datetime64_any_dtype(series_or_index.dtype)
        or isinstance(series_or_index.dtype, pd.DatetimeTZDtype)
    ):
        parsed_idx, was_tz_aware = _to_naive_index(series_or_index, idx_name)
        return parsed_idx, int(parsed_idx.isna().sum()), was_tz_aware, None

    raw = (
        series_or_index.reset_index(drop=True)
        if isinstance(series_or_index, pd.Series)
        else pd.Series(series_or_index, dtype="object")
    )

    if len(raw) == 0:
        return pd.DatetimeIndex([], name=idx_name), 0, False, None

    # Explicit format requested by caller
    if date_format is not None:
        parsed = pd.to_datetime(raw, format=date_format, errors="coerce")
        if parsed.dtype == object:
            parsed = pd.to_datetime(raw, format=date_format, errors="coerce", utc=True)
            parsed_idx = pd.DatetimeIndex(parsed.dt.tz_localize(None), name=idx_name)
            return parsed_idx, int(parsed_idx.isna().sum()), True, None
        parsed_idx, was_tz_aware = _to_naive_index(parsed, idx_name)
        return parsed_idx, int(parsed_idx.isna().sum()), was_tz_aware, None

    # Default: strict ISO 8601 (%Y-%m-%d, optionally with time)
    raw_obj = raw.astype("object")
    raw_str_non_null = [str(v).strip() for v in raw_obj if pd.notna(v) and str(v).strip() != ""]

    iso_was_tz = False
    try:
        parsed_iso = pd.to_datetime(raw_obj, format="ISO8601", errors="coerce")
    except (ValueError, TypeError):
        # Mixed timezone offsets can fail without utc=True
        parsed_iso = pd.to_datetime(raw_obj, format="ISO8601", errors="coerce", utc=True)
        iso_was_tz = True

    if parsed_iso.dtype == object:
        parsed_iso = pd.to_datetime(raw_obj, format="ISO8601", errors="coerce", utc=True)
        iso_was_tz = True

    if parsed_iso.notna().any() or not raw_str_non_null:
        parsed_idx, was_tz = _to_naive_index(parsed_iso, idx_name)
        return parsed_idx, int(parsed_idx.isna().sum()), (was_tz or iso_was_tz), None

    # ISO matched nothing despite non-empty input: infer format and flag it
    inferred = _infer_format(raw_str_non_null)
    if inferred is None:
        parsed_idx = pd.DatetimeIndex([pd.NaT] * len(raw), name=idx_name)
        return parsed_idx, int(parsed_idx.isna().sum()), False, None

    parsed_inf = pd.to_datetime(raw_obj, format=inferred, errors="coerce")
    if parsed_inf.dtype == object:
        parsed_inf = pd.to_datetime(raw_obj, format=inferred, errors="coerce", utc=True)
        parsed_idx = pd.DatetimeIndex(parsed_inf.dt.tz_localize(None), name=idx_name)
        return parsed_idx, int(parsed_idx.isna().sum()), True, inferred

    parsed_idx, was_tz_aware = _to_naive_index(parsed_inf, idx_name)
    return parsed_idx, int(parsed_idx.isna().sum()), was_tz_aware, inferred
