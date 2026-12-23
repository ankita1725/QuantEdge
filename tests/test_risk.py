"""Unit tests for the Phase 3 Risk Engine (volatility, sharpe, drawdown, VaR/CVaR, report).

Includes the golden vector verified by hand, brute-force Python loop cross-checks
on real sample data, mathematical properties, and edge-case tests.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from portfolio.portfolio_manager import compute_portfolio
from risk.drawdown import (
    calmar_ratio,
    drawdown_details,
    drawdown_series,
    equity_from_returns,
    max_drawdown,
)
from risk.risk_report import (
    RiskReport,
    build_risk_report,
    build_risk_report_from_returns,
)
from risk.sharpe import (
    annualised_downside_deviation,
    annualised_return_cagr,
    daily_risk_free,
    downside_deviation,
    sharpe_ratio,
    sortino_ratio,
)
from risk.var_cvar import historical_cvar, historical_var
from risk.volatility import annualised_volatility, rolling_volatility


def _golden_returns() -> pd.Series:
    """Golden vector r = [0.01, -0.02, 0.03, -0.01, 0.02] indexed 1..5."""
    return pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.02],
        index=pd.Index([1, 2, 3, 4, 5], name="t"),
        name="golden",
    )


# ---------------------------------------------------------------------------
# Golden Vector Tests (all hand arithmetic in comments)
# ---------------------------------------------------------------------------
def test_golden_vector_all_metrics_rf_zero() -> None:
    """Verify every Phase 3 metric against the golden vector with rf_annual=0.

    Golden vector: r = [0.01, -0.02, 0.03, -0.01, 0.02], N = 5, rf_annual = 0
      mean     = (0.01 - 0.02 + 0.03 - 0.01 + 0.02) / 5 = 0.03 / 5 = 0.006
      var(ddof=1) = ((0.004)^2 + (-0.026)^2 + (0.024)^2 + (-0.016)^2 + (0.014)^2) / 4
                  = (0.000016 + 0.000676 + 0.000576 + 0.000256 + 0.000196) / 4 = 0.00043
      std(ddof=1) = sqrt(0.00043) = 0.020736441353
      ann_vol     = std * sqrt(252) = 0.329180801384
      Sharpe      = (0.006 * 252) / (0.020736441353 * sqrt(252)) = 4.593220484432
      DD_daily    = sqrt((0 + (-0.02)^2 + 0 + (-0.01)^2 + 0) / 5)
                  = sqrt(0.0005 / 5) = sqrt(0.0001) = 0.01
      Sortino     = (0.006 * 252) / (0.01 * sqrt(252)) = 9.524704719833
      Equity (V0=1):
        V_0 = 1.0
        V_1 = 1.0 * 1.01 = 1.01
        V_2 = 1.01 * 0.98 = 0.9898
        V_3 = 0.9898 * 1.03 = 1.019494
        V_4 = 1.019494 * 0.99 = 1.00929906
        V_5 = 1.00929906 * 1.02 = 1.0294850412
      Drawdown series: [0, 0, -0.02, 0, -0.01, 0]
      MDD = -0.02, peak index=1, trough index=2, recovery index=3
      VaR95  = -np.quantile(r, 0.05, method="linear") = -(-0.018) = 0.018
      CVaR95 = -mean(r[r <= -0.018]) = -mean([-0.02]) = 0.02
      CAGR   = 1.0294850412^(252/5) - 1 = 3.325636719291
      Calmar = CAGR / 0.02 = 166.28183596456
    """
    r = _golden_returns()

    assert annualised_volatility(r) == pytest.approx(0.329180801384, abs=1e-9)
    assert sharpe_ratio(r, rf_annual=0.0) == pytest.approx(4.593220484432, abs=1e-9)

    dd_daily = downside_deviation(r, mar_daily=0.0)
    assert dd_daily == pytest.approx(0.01, abs=1e-12)
    assert annualised_downside_deviation(r, mar_daily=0.0) == pytest.approx(
        0.01 * math.sqrt(252.0), abs=1e-12
    )
    assert sortino_ratio(r, rf_annual=0.0) == pytest.approx(9.524704719833, abs=1e-9)

    eq = equity_from_returns(r, v0=1.0)
    expected_eq = pd.Series(
        [1.0, 1.01, 0.9898, 1.019494, 1.00929906, 1.0294850412],
        index=pd.Index([0, 1, 2, 3, 4, 5], name="t"),
        name="equity_curve",
    )
    pd.testing.assert_series_equal(eq, expected_eq, atol=1e-9, rtol=1e-9)

    dd = drawdown_series(eq)
    expected_dd = pd.Series(
        [0.0, 0.0, -0.02, 0.0, -0.01, 0.0],
        index=eq.index,
        name="drawdown",
    )
    pd.testing.assert_series_equal(dd, expected_dd, atol=1e-12)

    assert max_drawdown(eq) == pytest.approx(-0.02, abs=1e-12)
    details = drawdown_details(eq)
    assert details.max_drawdown == pytest.approx(-0.02, abs=1e-12)
    assert details.peak_date == 1
    assert details.trough_date == 2
    assert details.recovery_date == 3
    assert details.drawdown_length_periods == 1
    assert details.recovery_length_periods == 1

    with pytest.warns(UserWarning, match="5 observation"):
        var95 = historical_var(r, confidence=0.95)
    with pytest.warns(UserWarning, match="5 observation"):
        cvar95 = historical_cvar(r, confidence=0.95)
    assert var95 == pytest.approx(0.018, abs=1e-12)
    assert cvar95 == pytest.approx(0.02, abs=1e-12)

    cagr = annualised_return_cagr(eq)
    assert cagr == pytest.approx(3.325636719291, abs=1e-9)
    assert calmar_ratio(eq) == pytest.approx(166.28183596456, abs=1e-9)


def test_golden_vector_rf_five_percent() -> None:
    """Verify daily_rf, Sharpe, and Sortino on golden vector with rf_annual=0.05."""
    r = _golden_returns()
    rf_d = daily_risk_free(0.05)
    assert rf_d == pytest.approx(0.000193630507, abs=1e-12)
    assert sharpe_ratio(r, rf_annual=0.05) == pytest.approx(4.444989216253766, abs=1e-9)
    assert sortino_ratio(r, rf_annual=0.05) == pytest.approx(9.111403541450674, abs=1e-9)


def test_golden_vector_rolling_volatility() -> None:
    """Trailing rolling_volatility(window=3, annualise=False) matches hand values."""
    r = _golden_returns()
    rv = rolling_volatility(r, window=3, annualise=False)
    assert pd.isna(rv.iloc[0])
    assert pd.isna(rv.iloc[1])
    assert rv.iloc[2] == pytest.approx(0.02516611, abs=1e-8)
    assert rv.iloc[3] == pytest.approx(0.02645751, abs=1e-8)
    assert rv.iloc[4] == pytest.approx(0.02081666, abs=1e-8)


# ---------------------------------------------------------------------------
# Brute-force loop cross-checks on real sample data
# ---------------------------------------------------------------------------
def test_bruteforce_loop_matches_vectorised_on_real_sample_data() -> None:
    """Plain Python loops for drawdown & downside dev match vectorised to 1e-12."""
    sample = load_sample()
    weights = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}
    res = compute_portfolio(sample.prices, weights, mode="constant_weight")
    r = res.portfolio_returns
    eq = res.equity_curve

    # Brute-force drawdown loop
    running_peak = -math.inf
    bf_dd = []
    for val in eq.tolist():
        if val > running_peak:
            running_peak = val
        bf_dd.append(val / running_peak - 1.0)
    vec_dd = drawdown_series(eq).to_numpy()
    np.testing.assert_allclose(vec_dd, np.array(bf_dd), atol=1e-12, rtol=1e-12)
    assert max_drawdown(eq) == pytest.approx(min(bf_dd), abs=1e-12)

    # Brute-force downside deviation loop (MAR = daily_rf(0.04))
    mar = daily_risk_free(0.04)
    sq_sum = 0.0
    for val in r.tolist():
        diff = val - mar
        if diff < 0.0:
            sq_sum += diff * diff
    bf_dd_daily = math.sqrt(sq_sum / len(r))
    assert downside_deviation(r, mar_daily=mar) == pytest.approx(bf_dd_daily, abs=1e-12)


# ---------------------------------------------------------------------------
# Mathematical properties
# ---------------------------------------------------------------------------
def test_mathematical_properties() -> None:
    """Scale invariance of Sharpe (rf=0), CVaR >= VaR, monotonic VaR, MDD in [-1,0]."""
    sample = load_sample()
    spy_res = compute_portfolio(sample.prices, {"SPY": 1.0}, mode="constant_weight")
    r = spy_res.portfolio_returns

    # Sharpe invariant to positive scaling when rf=0
    assert sharpe_ratio(r * 2.0, rf_annual=0.0) == pytest.approx(
        sharpe_ratio(r, rf_annual=0.0), abs=1e-12
    )

    # CVaR >= VaR across confidence levels, and VaR non-decreasing with confidence
    var90 = historical_var(r, confidence=0.90)
    var95 = historical_var(r, confidence=0.95)
    var99 = historical_var(r, confidence=0.99)
    cvar90 = historical_cvar(r, confidence=0.90)
    cvar95 = historical_cvar(r, confidence=0.95)
    cvar99 = historical_cvar(r, confidence=0.99)

    assert cvar90 >= var90 - 1e-15
    assert cvar95 >= var95 - 1e-15
    assert cvar99 >= var99 - 1e-15
    assert var90 <= var95 <= var99

    # MDD in [-1, 0]
    mdd = max_drawdown(spy_res.equity_curve)
    assert -1.0 <= mdd <= 0.0

    # Monotonically increasing equity curve -> MDD=0, recovery_date is not None
    mono_eq = pd.Series([100.0, 101.0, 103.0, 106.0], index=pd.date_range("2024-01-01", periods=4))
    assert max_drawdown(mono_eq) == 0.0
    mono_details = drawdown_details(mono_eq)
    assert mono_details.max_drawdown == 0.0
    assert mono_details.recovery_date is not None
    assert mono_details.drawdown_length_periods == 0
    assert mono_details.recovery_length_periods == 0
    assert math.isnan(calmar_ratio(mono_eq))


# ---------------------------------------------------------------------------
# Edge cases & RiskReport
# ---------------------------------------------------------------------------
def test_edge_cases_constant_positive_single_nan_unrecovered() -> None:
    """Handle constant returns, all-positive returns, short/NaN/invalid inputs, unrecovered DD."""
    idx = pd.date_range("2024-01-02", periods=5, freq="B")

    # Constant returns -> Sharpe NaN (including floating-point noise ~1e-19)
    for const_val in (0.01, 0.001, 0.0003, 1.0 / 300.0):
        const_long = pd.Series(
            [const_val] * 252,
            index=pd.date_range("2024-01-02", periods=252, freq="B"),
        )
        for rf in (0.0, 0.05):
            assert math.isnan(sharpe_ratio(const_long, rf_annual=rf)), (
                f"Expected NaN Sharpe for const={const_val}, rf={rf}"
            )
    const_300 = pd.Series(
        [0.001] * 300,
        index=pd.date_range("2024-01-02", periods=300, freq="B"),
    )
    assert math.isnan(sharpe_ratio(const_300, rf_annual=0.03))
    assert math.isnan(sortino_ratio(const_300, rf_annual=0.0))

    # equity_from_returns respects explicit start_label
    custom_start = pd.Timestamp("2023-12-29")
    eq_labeled = equity_from_returns(
        pd.Series([0.01, 0.02], index=idx[:2]),
        v0=100.0,
        start_label=custom_start,
    )
    assert eq_labeled.index[0] == custom_start
    assert eq_labeled.iloc[0] == pytest.approx(100.0)
    assert eq_labeled.iloc[1] == pytest.approx(101.0)
    assert eq_labeled.iloc[2] == pytest.approx(103.02)

    # All-positive returns -> negative VaR (unclipped) and Sortino NaN (rf=0)
    pos_r = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=idx)
    with pytest.warns(UserWarning, match="5 observation"):
        pos_var = historical_var(pos_r, confidence=0.95)
    assert pos_var < 0.0
    assert math.isnan(sortino_ratio(pos_r, rf_annual=0.0))

    # Single observation raises for vol and Sharpe
    single = pd.Series([0.01], index=idx[:1])
    with pytest.raises(ValueError, match="at least 2"):
        annualised_volatility(single)
    with pytest.raises(ValueError, match="at least 2"):
        sharpe_ratio(single)

    # Empty, NaN, inf, non-Series inputs raise ValueError
    with pytest.raises(ValueError, match="empty"):
        annualised_volatility(pd.Series([], dtype="float64"))
    with pytest.raises(ValueError, match="NaN"):
        sharpe_ratio(pd.Series([0.01, np.nan, 0.02], index=idx[:3]))
    with pytest.raises(ValueError, match="infinite"):
        historical_var(pd.Series([0.01, np.inf, 0.02], index=idx[:3]))
    with pytest.raises(ValueError, match="pandas Series"):
        annualised_volatility([0.01, 0.02])  # type: ignore[arg-type]

    # Invalid VaR confidence
    with pytest.raises(ValueError, match="0 < confidence < 1"):
        historical_var(pos_r, confidence=1.0)
    with pytest.raises(ValueError, match="0 < confidence < 1"):
        historical_cvar(pos_r, confidence=0.0)

    # Unrecovered drawdown -> recovery_date is None, recovery_length_periods is None
    unrec_eq = pd.Series([100.0, 120.0, 90.0, 100.0, 110.0], index=idx)
    unrec_details = drawdown_details(unrec_eq)
    assert unrec_details.max_drawdown == pytest.approx(90.0 / 120.0 - 1.0, abs=1e-12)
    assert unrec_details.peak_date == idx[1]
    assert unrec_details.trough_date == idx[2]
    assert unrec_details.recovery_date is None
    assert unrec_details.recovery_length_periods is None
    assert unrec_details.drawdown_length_periods == 1

    # Series ending exactly at its peak still reports historical MDD accurately
    end_peak_eq = pd.Series([100.0, 80.0, 100.0, 130.0], index=idx[:4])
    end_peak_details = drawdown_details(end_peak_eq)
    assert end_peak_details.max_drawdown == pytest.approx(-0.20, abs=1e-12)
    assert end_peak_details.peak_date == idx[0]
    assert end_peak_details.trough_date == idx[1]
    assert end_peak_details.recovery_date == idx[2]


def test_risk_report_and_short_sample_warning_and_no_mutation() -> None:
    """RiskReport collects short-sample/NaN warnings, renders frame/dict, and preserves inputs."""
    r = _golden_returns()
    snapshot = r.copy(deep=True)

    # Report builder suppresses duplicate UserWarning (direct historical_var/cvar still warn)
    report = build_risk_report_from_returns(r, rf_annual=0.0, confidence=0.95, label="golden")

    assert isinstance(report, RiskReport)
    assert report.mode == "golden"
    assert report.n_observations == 5
    assert any("Short sample" in w for w in report.warnings)
    assert report.sharpe == pytest.approx(4.593220484432, abs=1e-9)
    assert report.to_dict()["mode"] == "golden"
    frame = report.to_frame()
    assert isinstance(frame, pd.DataFrame)
    assert "Sharpe Ratio" in frame.index
    pd.testing.assert_series_equal(r, snapshot)

    # build_risk_report preserves portfolio mode
    sample = load_sample()
    pr = compute_portfolio(sample.prices, {"SPY": 1.0}, mode="buy_and_hold")
    full_report = build_risk_report(pr, rf_annual=0.04, confidence=0.95)
    assert full_report.mode == "buy_and_hold"
    assert full_report.rf_annual == 0.04
    assert full_report.n_observations == len(pr.portfolio_returns)
    assert full_report.warnings == []  # N >= 252 and finite ratios
