"""Unit tests for core.data_loader.

Synthetic hand-crafted fixtures are used for unit tests. The offline sample
dataset test verifies ``data/sample_prices.csv`` passes validation without
network access.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import (
    MarketData,
    fetch_yfinance,
    load_csv,
    load_long_csv,
    load_sample,
    load_wide_csv,
)
from core.validation import validate_prices


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
SYNTHETIC_WIDE_CSV = """Date,AAA,BBB
2024-01-02,100.0,200.0
2024-01-03,105.0,198.0
2024-01-04,102.0,202.0
"""

SYNTHETIC_LONG_CSV = """Date,Symbol,Close,Volume
2024-01-02,AAA,100.0,1000
2024-01-02,BBB,200.0,2000
2024-01-03,AAA,105.0,1100
2024-01-03,BBB,198.0,2100
2024-01-04,AAA,102.0,1200
2024-01-04,BBB,202.0,2200
"""


def test_wide_and_long_load_identical_prices() -> None:
    """Wide and long CSV loaders produce identical prices DataFrames."""
    wide_data = load_wide_csv(StringIO(SYNTHETIC_WIDE_CSV))
    long_data = load_long_csv(StringIO(SYNTHETIC_LONG_CSV))

    assert isinstance(wide_data, MarketData)
    assert isinstance(long_data, MarketData)
    assert wide_data.format_detected == "wide"
    assert long_data.format_detected == "long"
    assert wide_data.volume is None
    assert long_data.volume is not None

    pd.testing.assert_frame_equal(wide_data.prices, long_data.prices)

    # Verify volume alignment and exact hand-coded values:
    # 2024-01-02: AAA=1000, BBB=2000; 2024-01-03: AAA=1100, BBB=2100; 2024-01-04: AAA=1200, BBB=2200
    assert list(long_data.volume.columns) == ["AAA", "BBB"]
    assert long_data.volume.loc["2024-01-03", "BBB"] == 2100


def test_load_csv_autodetects_wide_and_long() -> None:
    """load_csv automatically detects wide vs. long schema."""
    wide_data = load_csv(StringIO(SYNTHETIC_WIDE_CSV))
    long_data = load_csv(StringIO(SYNTHETIC_LONG_CSV))

    assert wide_data.format_detected == "wide"
    assert long_data.format_detected == "long"
    pd.testing.assert_frame_equal(wide_data.prices, long_data.prices)


def test_load_wide_csv_missing_date_column_raises() -> None:
    """Wide CSV without a Date column raises a clear ValueError."""
    bad_csv = "Day,AAA\n2024-01-02,100.0\n"
    with pytest.raises(ValueError, match="Date"):
        load_wide_csv(StringIO(bad_csv))


def test_load_long_csv_missing_required_columns_raises() -> None:
    """Long CSV missing Close raises a clear ValueError."""
    bad_csv = "Date,Symbol,Price\n2024-01-02,AAA,100.0\n"
    with pytest.raises(ValueError, match="Close"):
        load_long_csv(StringIO(bad_csv))


def test_load_wide_csv_missing_file_raises() -> None:
    """Missing CSV path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_wide_csv(Path("nonexistent_quantedge_file_12345.csv"))


def test_load_wide_csv_preserves_bad_date_as_nat() -> None:
    """Unparseable date strings become NaT and are counted in metadata."""
    csv_text = "Date,AAA\n2024-01-02,100.0\nnot-a-date,101.0\n2024-01-04,102.0\n"
    data = load_wide_csv(StringIO(csv_text))
    assert data.metadata["invalid_date_count"] == 1
    assert data.prices.index.isna().sum() == 1


def test_load_long_csv_preserves_duplicate_dates() -> None:
    """Long CSV loader preserves duplicate (Date, Symbol) entries for validation."""
    csv_text = """Date,Symbol,Close
2024-01-02,AAA,100.0
2024-01-02,AAA,101.0
2024-01-03,AAA,102.0
"""
    data = load_long_csv(StringIO(csv_text))
    assert len(data.prices) == 3
    assert data.prices.index.duplicated().sum() == 1
    assert data.prices["AAA"].tolist() == [100.0, 101.0, 102.0]


def test_fetch_yfinance_error_when_empty() -> None:
    """fetch_yfinance raises a clear ValueError if yfinance returns empty data."""
    with patch("yfinance.download", return_value=pd.DataFrame()):
        with pytest.raises(ValueError, match="No market data returned"):
            fetch_yfinance(["INVALID_TICKER"], start="2024-01-01", end="2024-01-10", use_cache=False)


def test_fetch_yfinance_error_when_offline() -> None:
    """fetch_yfinance raises a clear RuntimeError when download fails."""
    with patch("yfinance.download", side_effect=ConnectionError("network unreachable")):
        with pytest.raises(RuntimeError, match="Failed to download market data"):
            fetch_yfinance(["AAPL"], start="2024-01-01", end="2024-01-10", use_cache=False)


def test_fetch_yfinance_caches_to_disk(tmp_path: Path) -> None:
    """fetch_yfinance writes cache on miss and reuses it on hit."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["AAA", "BBB"]])
    fake_raw = pd.DataFrame(
        [[10.0, 20.0, 100, 200], [11.0, 21.0, 110, 210], [12.0, 22.0, 120, 220]],
        index=dates,
        columns=cols,
    )

    with patch("yfinance.download", return_value=fake_raw) as mock_dl:
        first = fetch_yfinance(["AAA", "BBB"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)
        assert not first.metadata["cache_hit"]
        assert mock_dl.call_count == 1
        assert mock_dl.call_args.kwargs["auto_adjust"] is True

        second = fetch_yfinance(["AAA", "BBB"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)
        assert second.metadata["cache_hit"]
        assert mock_dl.call_count == 1  # served from cache

    pd.testing.assert_frame_equal(first.prices, second.prices, check_freq=False)
    assert second.volume is not None
    pd.testing.assert_frame_equal(first.volume, second.volume, check_freq=False)


def test_fetch_yfinance_refresh_overwrites_cache(tmp_path: Path) -> None:
    """refresh=True bypasses the local cache and overwrites cached files."""
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    cols = pd.MultiIndex.from_product([["Close"], ["AAA"]])
    raw_v1 = pd.DataFrame([[10.0], [11.0]], index=dates, columns=cols)
    raw_v2 = pd.DataFrame([[20.0], [22.0]], index=dates, columns=cols)

    with patch("yfinance.download", return_value=raw_v1) as mock_dl:
        fetch_yfinance(["AAA"], "2024-01-02", "2024-01-04", cache_dir=tmp_path)
        assert mock_dl.call_count == 1

    with patch("yfinance.download", return_value=raw_v2) as mock_dl:
        refreshed = fetch_yfinance(
            ["AAA"], "2024-01-02", "2024-01-04", cache_dir=tmp_path, refresh=True
        )
        assert mock_dl.call_count == 1
        assert refreshed.metadata["cache_hit"] is False
        assert refreshed.metadata["refreshed"] is True
        assert refreshed.prices["AAA"].tolist() == [20.0, 22.0]

    # Subsequent cached read must return the overwritten v2 data
    with patch("yfinance.download") as mock_dl:
        from_cache = fetch_yfinance(["AAA"], "2024-01-02", "2024-01-04", cache_dir=tmp_path)
        assert mock_dl.call_count == 0
        assert from_cache.metadata["cache_hit"] is True
        assert from_cache.prices["AAA"].tolist() == [20.0, 22.0]


def test_non_iso_dates_warn_when_inferred_and_parse_with_explicit_format() -> None:
    """Non-ISO dates warn when inferred and honor explicit date_format='%d/%m/%Y'."""
    csv_text = """Date,AAA
02/01/2024,100.0
03/01/2024,101.0
04/01/2024,102.0
05/01/2024,103.0
"""
    inferred_data = load_csv(StringIO(csv_text))
    assert "date_format_inferred" in inferred_data.metadata
    inferred_fmt = inferred_data.metadata["date_format_inferred"]
    report_inferred = validate_prices(inferred_data.prices)
    assert any(
        f"Date format was inferred as {inferred_fmt}" in w
        for w in report_inferred.warnings
    )

    explicit_data = load_csv(StringIO(csv_text), date_format="%d/%m/%Y")
    assert "date_format_inferred" not in explicit_data.metadata
    expected_dates = pd.DatetimeIndex(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"], name="Date"
    )
    pd.testing.assert_index_equal(explicit_data.prices.index, expected_dates)
    report_explicit = validate_prices(explicit_data.prices)
    assert not any("Date format was inferred" in w for w in report_explicit.warnings)

    # Also verify load_long_csv respects explicit date_format
    long_csv_text = """Date,Symbol,Close
02/01/2024,AAA,100.0
03/01/2024,AAA,101.0
"""
    long_explicit = load_long_csv(StringIO(long_csv_text), date_format="%d/%m/%Y")
    pd.testing.assert_index_equal(
        long_explicit.prices.index,
        pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"),
    )


def test_load_sample_offline_passes_validation() -> None:
    """load_sample() loads bundled real sample data offline and passes validation."""
    assert config.SAMPLE_PRICES_PATH.exists(), (
        f"Expected real sample data at {config.SAMPLE_PRICES_PATH}"
    )
    sample = load_sample()
    assert list(sample.prices.columns) == config.DEFAULT_TICKERS
    assert isinstance(sample.prices.index, pd.DatetimeIndex)
    assert sample.prices.index.tz is None
    assert sample.prices.index.is_monotonic_increasing
    assert not sample.prices.index.duplicated().any()

    report = validate_prices(sample.prices, expected_assets=config.DEFAULT_TICKERS)
    assert report.is_valid, f"Sample data failed validation:\n{report.summary()}"
    assert len(sample.prices) >= config.MIN_OBSERVATIONS_RISK
    assert np.isfinite(sample.prices.to_numpy()).all()
