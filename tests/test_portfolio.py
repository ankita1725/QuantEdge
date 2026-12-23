"""Unit tests for portfolio.allocation and portfolio.portfolio_manager.

Synthetic fixtures are used for hand-computable checks (arithmetic shown in
comments). The covariance-volatility identity test uses the real bundled
sample dataset via ``core.data_loader.load_sample()``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from portfolio.allocation import equal_weights, validate_weights, weights_from_percentages
from portfolio.portfolio_manager import (
    asset_return_summary,
    compute_portfolio,
    correlation_intelligence,
    correlation_matrix,
    covariance_matrix,
    portfolio_volatility,
)


# ---------------------------------------------------------------------------
# B1: Weight validation & allocation builder tests
# ---------------------------------------------------------------------------
def test_validate_weights_valid_and_equal_weights() -> None:
    """Valid weights pass in exact universe order; equal_weights sums to 1."""
    assets = ["AAA", "BBB", "CCC"]
    w = validate_weights({"CCC": 0.25, "AAA": 0.40, "BBB": 0.35}, assets)
    assert list(w.index) == assets
    assert w.tolist() == pytest.approx([0.40, 0.35, 0.25], abs=1e-12)

    eq = equal_weights(assets)
    assert list(eq.index) == assets
    assert eq.tolist() == pytest.approx([1.0 / 3.0] * 3, abs=1e-12)
    assert eq.sum() == pytest.approx(1.0, abs=1e-12)


def test_validate_weights_rejects_bad_sum_no_silent_renorm() -> None:
    """Weights summing to 0.999 raise ValueError instead of being renormalised."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_weights({"AAA": 0.50, "BBB": 0.499}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_weights({"AAA": 0.60, "BBB": 0.50}, ["AAA", "BBB"])


def test_validate_weights_rejects_negative_missing_extra_nan_inf() -> None:
    """Negative, missing, extra, NaN, inf, empty, and duplicate inputs fail."""
    with pytest.raises(ValueError, match="Negative"):
        validate_weights({"AAA": 1.2, "BBB": -0.2}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="Missing"):
        validate_weights({"AAA": 1.0}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="Unknown"):
        validate_weights({"AAA": 0.5, "BBB": 0.5, "CCC": 0.0}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="finite"):
        validate_weights({"AAA": float("nan"), "BBB": 1.0}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="finite"):
        validate_weights({"AAA": float("inf"), "BBB": 0.0}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="finite"):
        validate_weights({"AAA": float("-inf"), "BBB": 1.0}, ["AAA", "BBB"])

    with pytest.raises(ValueError, match="empty"):
        validate_weights({}, [])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_weights({"AAA": 1.0}, ["AAA", "AAA"])

    with pytest.raises(ValueError, match="empty"):
        equal_weights([])

    with pytest.raises(ValueError, match="Duplicate"):
        equal_weights(["AAA", "AAA"])


def test_weights_from_percentages_converts_and_validates() -> None:
    """40/35/25 converts to 0.40/0.35/0.25 and invalid percentages fail."""
    w = weights_from_percentages({"AAA": 40, "BBB": 35, "CCC": 25})
    assert w.to_dict() == pytest.approx({"AAA": 0.40, "BBB": 0.35, "CCC": 0.25})

    with pytest.raises(ValueError, match="sum to 1.0"):
        weights_from_percentages({"AAA": 40, "BBB": 40, "CCC": 19})

    with pytest.raises(ValueError, match="Negative"):
        weights_from_percentages({"AAA": 110, "BBB": -10})


# ---------------------------------------------------------------------------
# B2: Portfolio return engine tests (hand-computed examples)
# ---------------------------------------------------------------------------
def test_constant_weight_vs_buy_and_hold_hand_calculation() -> None:
    """Verify both modes against hand arithmetic on A=[100,110,121], B=[100,90,81].

    Hand calculation (w = (0.5, 0.5), V0 = 10,000):
      Individual simple returns:
        A: R_1 = 110/100 - 1 = +0.10, R_2 = 121/110 - 1 = +0.10
        B: R_1 =  90/100 - 1 = -0.10, R_2 =  81/90  - 1 = -0.10

      constant_weight (daily rebalanced):
        R_p,1 = 0.5*(+0.10) + 0.5*(-0.10) = 0.00
        R_p,2 = 0.5*(+0.10) + 0.5*(-0.10) = 0.00
        Equity curve (incl. V0): [10000.0, 10000.0, 10000.0]

      buy_and_hold (fixed shares at t0, drifting weights):
        V_0 = 10000 * (0.5 * 100/100 + 0.5 * 100/100) = 10000.0
        V_1 = 10000 * (0.5 * 110/100 + 0.5 *  90/100) = 10000 * (0.55 + 0.45) = 10000.0
        V_2 = 10000 * (0.5 * 121/100 + 0.5 *  81/100) = 10000 * (0.605 + 0.405) = 10100.0
        R_p,1 = 10000/10000 - 1 = 0.00
        R_p,2 = 10100/10000 - 1 = +0.01
    """
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 121.0], "B": [100.0, 90.0, 81.0]},
        index=dates,
    )
    weights = {"A": 0.5, "B": 0.5}

    cw = compute_portfolio(prices, weights, mode="constant_weight", initial_capital=10_000.0)
    bh = compute_portfolio(prices, weights, mode="buy_and_hold", initial_capital=10_000.0)

    # constant_weight assertions
    assert cw.mode == "constant_weight"
    assert "constant_weight" in cw.describe()
    pd.testing.assert_series_equal(
        cw.portfolio_returns,
        pd.Series([0.0, 0.0], index=dates[1:], name="portfolio_return"),
        atol=1e-12,
    )
    pd.testing.assert_series_equal(
        cw.equity_curve,
        pd.Series([10_000.0, 10_000.0, 10_000.0], index=dates, name="equity_curve"),
        atol=1e-12,
    )

    # buy_and_hold assertions
    assert bh.mode == "buy_and_hold"
    assert "buy_and_hold" in bh.describe()
    pd.testing.assert_series_equal(
        bh.portfolio_returns,
        pd.Series([0.0, 0.01], index=dates[1:], name="portfolio_return"),
        atol=1e-12,
    )
    pd.testing.assert_series_equal(
        bh.equity_curve,
        pd.Series([10_000.0, 10_000.0, 10_100.0], index=dates, name="equity_curve"),
        atol=1e-12,
    )

    # The two modes must differ on day 2 (+100 equity / +1% return in buy_and_hold)
    assert bh.equity_curve.iloc[-1] != pytest.approx(cw.equity_curve.iloc[-1])


def test_single_asset_portfolio_matches_asset_return_both_modes() -> None:
    """A 100% single-asset portfolio matches that asset's return in both modes."""
    dates = pd.date_range("2024-01-02", periods=4, freq="B", name="Date")
    prices = pd.DataFrame(
        {"A": [100.0, 105.0, 102.9, 113.19], "B": [50.0, 40.0, 60.0, 55.0]},
        index=dates,
    )
    # A returns: [0.05, -0.02, 0.10]
    expected_ret = pd.Series([0.05, -0.02, 0.10], index=dates[1:], name="portfolio_return")

    cw = compute_portfolio(prices, {"A": 1.0}, mode="constant_weight")
    bh = compute_portfolio(prices, {"A": 1.0}, mode="buy_and_hold")

    pd.testing.assert_series_equal(cw.portfolio_returns, expected_ret, atol=1e-12)
    pd.testing.assert_series_equal(bh.portfolio_returns, expected_ret, atol=1e-12)
    pd.testing.assert_series_equal(cw.equity_curve, bh.equity_curve, atol=1e-12)


def test_portfolio_volatility_identity_on_real_sample_data() -> None:
    """sqrt(w' Σ_ann w) equals std(R_p, ddof=1)*sqrt(252) to 1e-12 on real data."""
    sample = load_sample()
    weights = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}

    res = compute_portfolio(sample.prices, weights, mode="constant_weight")
    cov_ann = covariance_matrix(res.asset_returns, annualise=True)

    vol_from_cov = portfolio_volatility(weights, cov_ann)
    vol_from_series = float(res.portfolio_returns.std(ddof=1) * math.sqrt(config.TRADING_DAYS))

    assert vol_from_cov == pytest.approx(vol_from_series, abs=1e-12, rel=1e-12)


def test_covariance_psd_and_correlation_properties_on_sample_data() -> None:
    """Covariance is symmetric PSD; correlation has diag=1 and entries in [-1, 1]."""
    sample = load_sample()
    res = compute_portfolio(
        sample.prices,
        {"AAPL": 0.2, "MSFT": 0.2, "GOOGL": 0.2, "NVDA": 0.2, "SPY": 0.2},
    )
    cov = covariance_matrix(res.asset_returns, annualise=True)
    corr = correlation_matrix(res.asset_returns)

    # Symmetry
    np.testing.assert_allclose(cov.to_numpy(), cov.to_numpy().T, atol=1e-12)
    np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T, atol=1e-12)

    # Positive semi-definiteness
    eigvals = np.linalg.eigvalsh(cov.to_numpy())
    assert np.all(eigvals >= -1e-12)

    # Correlation diagonal = 1 and bounds [-1, 1]
    np.testing.assert_allclose(np.diag(corr.to_numpy()), np.ones(len(corr)), atol=1e-12)
    assert np.all(corr.to_numpy() >= -1.0 - 1e-12)
    assert np.all(corr.to_numpy() <= 1.0 + 1e-12)


def test_diversification_ratio_perfect_and_uncorrelated_cases() -> None:
    """Perfectly correlated -> DR = 1.0; uncorrelated equal-vol w=(0.5,0.5) -> DR = sqrt(2)."""
    # Case 1: Perfectly correlated assets with different vols (0.10, 0.30), w=(0.4, 0.6)
    # σ_p = 0.4*0.10 + 0.6*0.30 = 0.22; sum(w_i σ_i) = 0.22 -> DR = 1.0
    corr_perf = pd.DataFrame([[1.0, 1.0], [1.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    cov_perf = pd.DataFrame(
        [[0.01, 0.03], [0.03, 0.09]], index=["A", "B"], columns=["A", "B"]
    )
    intel_perf = correlation_intelligence(
        corr_perf, threshold=0.8, weights={"A": 0.4, "B": 0.6}, cov=cov_perf
    )
    assert intel_perf.diversification_ratio == pytest.approx(1.0, abs=1e-12)
    assert intel_perf.high_correlation_pairs == [("A", "B", pytest.approx(1.0))]
    assert intel_perf.average_pairwise_correlation == pytest.approx(1.0, abs=1e-12)

    # Case 2: Uncorrelated equal-vol assets (σ = 0.20 each), w = (0.5, 0.5)
    # σ_p = sqrt(0.25*0.04 + 0.25*0.04) = sqrt(0.02) = 0.20 / sqrt(2)
    # sum(w_i σ_i) = 0.5*0.20 + 0.5*0.20 = 0.20
    # DR = 0.20 / (0.20 / sqrt(2)) = sqrt(2) ≈ 1.4142135623730951
    corr_uncorr = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    cov_uncorr = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.04]], index=["A", "B"], columns=["A", "B"]
    )
    intel_uncorr = correlation_intelligence(
        corr_uncorr, threshold=0.8, weights={"A": 0.5, "B": 0.5}, cov=cov_uncorr
    )
    assert intel_uncorr.diversification_ratio == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert intel_uncorr.high_correlation_pairs == []
    assert intel_uncorr.average_pairwise_correlation == pytest.approx(0.0, abs=1e-12)

    # Also verify calling correlation_intelligence without optional weights/cov works
    intel_default = correlation_intelligence(corr_uncorr, threshold=0.8)
    assert intel_default.diversification_ratio == pytest.approx(math.sqrt(2.0), abs=1e-12)


def test_nan_input_raises_and_inputs_not_mutated() -> None:
    """NaN prices raise ValueError; valid calls never mutate input DataFrame or dict."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    bad_prices = pd.DataFrame({"A": [100.0, np.nan, 102.0], "B": [50.0, 51.0, 52.0]}, index=dates)
    with pytest.raises(ValueError, match="NaN"):
        compute_portfolio(bad_prices, {"A": 0.5, "B": 0.5})

    good_prices = pd.DataFrame({"A": [100.0, 105.0, 110.25], "B": [50.0, 50.0, 50.0]}, index=dates)
    snapshot = good_prices.copy(deep=True)
    weights = {"A": 0.6, "B": 0.4}
    weights_copy = dict(weights)

    res = compute_portfolio(good_prices, weights, mode="buy_and_hold")
    res.equity_curve.iloc[0] = -1.0  # mutate output

    pd.testing.assert_frame_equal(good_prices, snapshot)
    assert weights == weights_copy


def test_asset_return_summary_hand_calculation() -> None:
    """Verify total_return, CAGR, and annualised volatility on A=[100, 110, 121]."""
    # N = 2 daily returns, trading_days = 252
    # total_return = 121/100 - 1 = 0.21
    # CAGR = (121/100)^(252/2) - 1 = 1.21^126 - 1
    # R = [0.10, 0.10] -> std(ddof=1) = 0.0 -> ann_vol = 0.0
    dates = pd.date_range("2024-01-02", periods=3, freq="B", name="Date")
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=dates)

    summary = asset_return_summary(prices)
    assert summary.loc["A", "total_return"] == pytest.approx(0.21, abs=1e-12)
    assert summary.loc["A", "cagr"] == pytest.approx((1.21 ** (252.0 / 2.0)) - 1.0, rel=1e-12)
    assert summary.loc["A", "annualised_volatility"] == pytest.approx(0.0, abs=1e-12)
