"""Unit tests for core.returns.

All fixtures are small synthetic series with expected values computed by hand
in comments.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from core.returns import align_returns, cumulative_returns, log_returns, simple_returns


def test_simple_returns_matches_hand_calculation() -> None:
    """Simple returns match hand-computed R_t = P_t / P_{t-1} - 1."""
    # Hand calculation:
    # Prices: [100, 110, 99, 99]
    # R_1 = 110/100 - 1 =  0.10
    # R_2 =  99/110 - 1 = -0.10
    # R_3 =  99/99  - 1 =  0.00
    dates = pd.date_range("2024-01-02", periods=4, freq="B", name="Date")
    prices = pd.Series([100.0, 110.0, 99.0, 99.0], index=dates, name="AAA")

    ret = simple_returns(prices)
    expected = pd.Series([0.10, -0.10, 0.00], index=dates[1:], name="AAA")
    pd.testing.assert_series_equal(ret, expected, atol=1e-12, rtol=1e-12)


def test_simple_returns_drop_first_false_keeps_nan() -> None:
    """When drop_first=False, first entry is NaN (never filled with 0)."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    prices = pd.Series([100.0, 105.0, 105.0], index=dates)

    ret = simple_returns(prices, drop_first=False)
    assert len(ret) == 3
    assert pd.isna(ret.iloc[0])
    assert ret.iloc[1] == pytest.approx(0.05)


def test_simple_returns_does_not_fill_missing_with_zero() -> None:
    """NaN prices propagate as NaN returns, never zero."""
    # Hand calculation:
    # Prices: [100, NaN, 120]
    # R_1 = NaN / 100 - 1 = NaN
    # R_2 = 120 / NaN - 1 = NaN
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    prices = pd.Series([100.0, np.nan, 120.0], index=dates)

    ret = simple_returns(prices)
    assert ret.isna().all()


def test_log_vs_simple_return_relationship() -> None:
    """Log returns satisfy r_t = ln(1 + R_t) and match hand-computed values."""
    # Hand calculation:
    # Prices: [100, 110, 99]
    # R_1 = 0.10  -> r_1 = ln(1.10) =  0.09531017980432493
    # R_2 = -0.10 -> r_2 = ln(0.90) = -0.10536051565782628
    # Multi-period sum: r_1 + r_2 = ln(99/100) = ln(0.99) = -0.01005033585350145
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    prices = pd.Series([100.0, 110.0, 99.0], index=dates, name="AAA")

    r_simple = simple_returns(prices)
    r_log = log_returns(prices)

    assert r_log.iloc[0] == pytest.approx(math.log(1.10), abs=1e-12)
    assert r_log.iloc[1] == pytest.approx(math.log(0.90), abs=1e-12)
    pd.testing.assert_series_equal(r_log, np.log1p(r_simple), atol=1e-12, rtol=1e-12)
    assert r_log.sum() == pytest.approx(math.log(99.0 / 100.0), abs=1e-12)


def test_cumulative_returns_matches_hand_calculation() -> None:
    """Cumulative returns match prod(1 + R_s) - 1."""
    # Hand calculation:
    # R = [0.10, -0.10, 0.20]
    # CR_1 = 1.10 - 1 =  0.10
    # CR_2 = 1.10 * 0.90 - 1 = 0.99 - 1 = -0.01
    # CR_3 = 0.99 * 1.20 - 1 = 1.188 - 1 = 0.188
    dates = pd.date_range("2024-01-03", periods=3, freq="B", name="Date")
    r = pd.Series([0.10, -0.10, 0.20], index=dates)

    cr = cumulative_returns(r)
    expected = pd.Series([0.10, -0.01, 0.188], index=dates)
    pd.testing.assert_series_equal(cr, expected, atol=1e-12, rtol=1e-12)


def test_align_returns_selects_assets_and_drops_nan_rows() -> None:
    """align_returns keeps only rows where all selected assets are valid."""
    dates = pd.date_range("2024-01-02", periods=5, freq="B", name="Date")
    df = pd.DataFrame(
        {
            "AAA": [100.0, 110.0, 121.0, 121.0, 133.1],
            "BBB": [50.0, 55.0, np.nan, 60.0, 66.0],
            "CCC": [10.0, 10.0, 10.0, 10.0, 10.0],
        },
        index=dates,
    )
    snapshot = df.copy(deep=True)

    # Selecting AAA and BBB:
    # Day 1 (01-03): AAA=0.10, BBB=0.10  -> KEPT
    # Day 2 (01-04): AAA=0.10, BBB=NaN   -> DROPPED
    # Day 3 (01-05): AAA=0.00, BBB=NaN   -> DROPPED
    # Day 4 (01-08): AAA=0.10, BBB=0.10  -> KEPT
    aligned = align_returns(df, assets=["AAA", "BBB"], method="simple")
    assert list(aligned.columns) == ["AAA", "BBB"]
    assert list(aligned.index) == [dates[1], dates[4]]
    assert aligned.loc[dates[1], "AAA"] == pytest.approx(0.10)
    assert aligned.loc[dates[1], "BBB"] == pytest.approx(0.10)
    assert aligned.loc[dates[4], "AAA"] == pytest.approx(0.10)
    assert aligned.loc[dates[4], "BBB"] == pytest.approx(0.10)

    # Input must never be mutated
    pd.testing.assert_frame_equal(df, snapshot)


def test_align_returns_errors_on_missing_asset_or_bad_method() -> None:
    """align_returns raises ValueError on unknown assets or invalid method."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    df = pd.DataFrame({"AAA": [100.0, 105.0, 110.0]}, index=dates)

    with pytest.raises(ValueError, match="XYZ"):
        align_returns(df, assets=["AAA", "XYZ"])
    with pytest.raises(ValueError, match="method"):
        align_returns(df, method="invalid")


def test_non_positive_prices_raise_value_error() -> None:
    """simple_returns and log_returns reject zero or negative prices."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    bad = pd.Series([100.0, 0.0, 105.0], index=dates)
    neg = pd.Series([100.0, -5.0, 105.0], index=dates)

    with pytest.raises(ValueError, match="strictly positive"):
        simple_returns(bad)
    with pytest.raises(ValueError, match="strictly positive"):
        log_returns(neg)
