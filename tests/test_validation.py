"""Unit tests for core.validation and core.preprocessing.

All price DataFrames in this module are synthetic test fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.preprocessing import clean_prices
from core.validation import ValidationReport, validate_prices


def _make_synthetic_prices(
    n_rows: int = 80,
    start: str = "2024-01-02",
) -> pd.DataFrame:
    """Create a clean synthetic price DataFrame for unit testing."""
    dates = pd.date_range(start, periods=n_rows, freq="B", name="Date")
    # Small deterministic daily moves (+0.1% / -0.05%) well below 40% threshold
    aaa = 100.0 * (1.001 ** np.arange(n_rows))
    bbb = 200.0 * (1.0005 ** np.arange(n_rows))
    return pd.DataFrame({"AAA": aaa, "BBB": bbb}, index=dates)


def test_clean_synthetic_data_is_valid_with_risk_length_warning() -> None:
    """80 rows >= MIN_OBSERVATIONS_LOAD (60) is valid, < 252 triggers a warning."""
    df = _make_synthetic_prices(n_rows=80)
    report = validate_prices(df, expected_assets=["AAA", "BBB"])

    assert isinstance(report, ValidationReport)
    assert report.is_valid
    assert report.errors == []
    assert any("Limited history" in w for w in report.warnings)


def test_duplicate_dates_detected_and_cleaned_keep_last() -> None:
    """Duplicate dates are reported by validation and deduplicated keep='last'."""
    df = _make_synthetic_prices(n_rows=65)
    dup_date = df.index[10]
    extra_row = pd.DataFrame({"AAA": [999.0], "BBB": [888.0]}, index=[dup_date])
    df_with_dup = pd.concat([df.iloc[:11], extra_row, df.iloc[11:]])

    report = validate_prices(df_with_dup)
    assert report.counts["duplicate_dates"] == 1
    assert any("duplicate" in w.lower() for w in report.warnings)

    cleaned, summary = clean_prices(df_with_dup)
    assert summary.duplicate_dates_removed == 1
    assert cleaned.index.duplicated().sum() == 0
    # Last occurrence must win: AAA=999.0, BBB=888.0 on dup_date
    assert cleaned.loc[dup_date, "AAA"] == 999.0
    assert cleaned.loc[dup_date, "BBB"] == 888.0


def test_missing_values_counts_and_longest_gap() -> None:
    """Validation reports per-asset missing counts and longest consecutive gap."""
    df = _make_synthetic_prices(n_rows=70)
    df.iloc[5:8, 0] = np.nan   # 3-day gap in AAA
    df.iloc[20, 0] = np.nan    # 1-day gap in AAA -> total=4, longest=3
    df.iloc[10:14, 1] = np.nan # 4-day gap in BBB -> total=4, longest=4

    report = validate_prices(df)
    assert report.is_valid  # missing values are warnings, not errors
    assert report.counts["missing_prices"] == {"AAA": 4, "BBB": 4}
    assert report.counts["longest_gap"] == {"AAA": 3, "BBB": 4}
    assert any("missing price" in w.lower() for w in report.warnings)


def test_zero_and_negative_prices_are_errors() -> None:
    """Zero and negative prices fail validation with errors."""
    df = _make_synthetic_prices(n_rows=65)
    df.iloc[3, 0] = 0.0
    df.iloc[7, 1] = -15.5

    report = validate_prices(df)
    assert not report.is_valid
    assert report.counts["non_positive_prices"] == {"AAA": 1, "BBB": 1}
    assert any("AAA" in e and "zero or negative" in e.lower() for e in report.errors)
    assert any("BBB" in e and "zero or negative" in e.lower() for e in report.errors)


def test_bad_date_strings_detected_with_coerce() -> None:
    """Unparseable date strings are counted and flagged as an error."""
    df = _make_synthetic_prices(n_rows=65)
    idx_labels = [str(d.date()) for d in df.index]
    idx_labels[2] = "not-a-date"
    idx_labels[5] = "2024-99-99"
    df_bad = df.copy()
    df_bad.index = pd.Index(idx_labels, name="Date")

    report = validate_prices(df_bad)
    assert not report.is_valid
    assert report.counts["unparseable_dates"] == 2
    assert any("unparseable" in e.lower() for e in report.errors)


def test_unsorted_dates_flagged_and_sorted_by_cleaning() -> None:
    """Non-monotonic dates trigger a warning and are sorted by clean_prices."""
    df = _make_synthetic_prices(n_rows=65)
    unsorted = df.iloc[::-1].copy()

    report = validate_prices(unsorted)
    assert report.is_valid
    assert report.counts["non_monotonic_dates"] is True
    assert any("not monotonically increasing" in w.lower() for w in report.warnings)

    cleaned, summary = clean_prices(unsorted)
    assert summary.sorted_dates is True
    assert cleaned.index.is_monotonic_increasing


def test_too_few_rows_is_error() -> None:
    """Fewer than MIN_OBSERVATIONS_LOAD (60) rows triggers a blocking error."""
    df = _make_synthetic_prices(n_rows=10)
    report = validate_prices(df)
    assert not report.is_valid
    assert any("Insufficient observations" in e for e in report.errors)


def test_missing_asset_column_is_error() -> None:
    """Requesting an expected asset column that is absent triggers an error."""
    df = _make_synthetic_prices(n_rows=65)
    report = validate_prices(df, expected_assets=["AAA", "MISSING"])
    assert not report.is_valid
    assert report.counts["missing_assets"] == ["MISSING"]
    assert any("MISSING" in e for e in report.errors)


def test_non_numeric_price_column_is_error() -> None:
    """Non-numeric price columns are flagged as errors without crashing."""
    df = _make_synthetic_prices(n_rows=65)
    df["BAD"] = "oops"
    report = validate_prices(df)
    assert not report.is_valid
    assert report.counts["non_numeric_columns"] == ["BAD"]
    assert any("non-numeric" in e.lower() for e in report.errors)


def test_suspicious_single_day_move_warning() -> None:
    """Daily move |return| > 40% is flagged as a warning."""
    df = _make_synthetic_prices(n_rows=65)
    # Jump from ~100.5 to 160.8 (~ +60% single-day move)
    df.iloc[5, 0] = df.iloc[4, 0] * 1.60
    report = validate_prices(df)
    assert report.is_valid  # warning only
    assert len(report.counts["suspicious_moves"]) >= 1
    assert report.counts["suspicious_moves"][0]["asset"] == "AAA"
    assert any("Suspicious single-day move" in w for w in report.warnings)


def test_validate_prices_none_and_non_dataframe() -> None:
    """validate_prices safely reports an error for None or non-DataFrame inputs."""
    report_none = validate_prices(None)  # type: ignore[arg-type]
    assert not report_none.is_valid
    assert any("DataFrame" in e for e in report_none.errors)

    report_str = validate_prices("abc")  # type: ignore[arg-type]
    assert not report_str.is_valid
    assert any("DataFrame" in e for e in report_str.errors)


def test_forward_fill_limit_fills_3_days_not_4() -> None:
    """A 3-day gap is fully filled; a 4-day gap is NOT filled at all (4 rows dropped)."""
    dates = pd.date_range("2024-01-02", periods=10, freq="B", name="Date")
    # Synthetic series:
    # idx 0: 100
    # idx 1,2,3: NaN (3 consecutive days -> WHOLE run filled with 100.0)
    # idx 4: 104
    # idx 5,6,7,8: NaN (4 consecutive days -> NONE filled; all 4 rows DROPPED)
    # idx 9: 110
    df = pd.DataFrame(
        {
            "AAA": [100.0, np.nan, np.nan, np.nan, 104.0, np.nan, np.nan, np.nan, np.nan, 110.0],
            "BBB": [50.0] * 10,
        },
        index=dates,
    )

    cleaned, summary = clean_prices(df, max_ffill_days=3)

    # Only the 3-day gap is filled (3 cells, 1 gap filled, 1 gap left unfilled)
    assert summary.cells_forward_filled == 3
    assert summary.cells_filled_by_asset == {"AAA": 3, "BBB": 0}
    assert summary.gaps_filled == 1
    assert summary.gaps_left_unfilled == 1
    # All 4 rows of the 4-day gap (idx 5,6,7,8) are dropped -> 10 - 4 = 6 rows
    assert summary.nan_rows_dropped == 4
    assert summary.rows_dropped == 4
    expected_dropped = [str(d.date()) for d in dates[5:9]]
    assert summary.dropped_row_dates == expected_dropped
    assert "more than one trading day" in summary.note
    assert len(cleaned) == 6
    assert cleaned.loc[dates[1:4], "AAA"].tolist() == [100.0, 100.0, 100.0]
    for d in dates[5:9]:
        assert d not in cleaned.index
    assert cleaned.loc[dates[9], "AAA"] == 110.0


def test_gap_in_one_asset_drops_rows_for_both_assets() -> None:
    """When one asset has a >3-day gap, alignment drops those rows for both assets."""
    dates = pd.date_range("2024-01-02", periods=8, freq="B", name="Date")
    df = pd.DataFrame(
        {
            "AAA": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "BBB": [20.0, np.nan, np.nan, np.nan, np.nan, 25.0, 26.0, 27.0],
        },
        index=dates,
    )

    cleaned, summary = clean_prices(df, max_ffill_days=3)

    assert summary.cells_forward_filled == 0
    assert summary.gaps_filled == 0
    assert summary.gaps_left_unfilled == 1
    assert summary.nan_rows_dropped == 4
    assert len(cleaned) == 4
    assert list(cleaned.index) == [dates[0], dates[5], dates[6], dates[7]]
    assert cleaned["AAA"].tolist() == [10.0, 15.0, 16.0, 17.0]
    assert cleaned["BBB"].tolist() == [20.0, 25.0, 26.0, 27.0]
    assert summary.dropped_row_dates == [str(d.date()) for d in dates[1:5]]


def test_trailing_nan_run_is_never_forward_filled() -> None:
    """A NaN run extending to the end of a series is never filled; rows are dropped."""
    dates = pd.date_range("2024-01-02", periods=6, freq="B", name="Date")
    df = pd.DataFrame(
        {
            "AAA": [100.0, 101.0, 102.0, 103.0, np.nan, np.nan],
            "BBB": [50.0, 51.0, 52.0, 53.0, 54.0, 55.0],
        },
        index=dates,
    )

    cleaned, summary = clean_prices(df, max_ffill_days=3)

    assert summary.cells_forward_filled == 0
    assert summary.gaps_filled == 0
    assert summary.gaps_left_unfilled == 1
    assert summary.nan_rows_dropped == 2
    assert summary.dropped_row_dates == [str(d.date()) for d in dates[4:]]
    assert len(cleaned) == 4
    assert list(cleaned.index) == list(dates[:4])


def test_clean_prices_never_mutates_input() -> None:
    """clean_prices leaves the caller's DataFrame completely unchanged."""
    df = _make_synthetic_prices(n_rows=10).iloc[::-1].copy()
    df.iloc[2, 0] = np.nan
    dup_row = df.iloc[[0]].copy()
    df = pd.concat([df, dup_row])
    snapshot = df.copy(deep=True)

    cleaned, _ = clean_prices(df)
    cleaned.iloc[0, 0] = -999.0  # mutate returned frame

    pd.testing.assert_frame_equal(df, snapshot)
