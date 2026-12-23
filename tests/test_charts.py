"""Unit tests for Phase 7 Plotly chart builders (visualization.charts).

The tests check that the plotted numbers equal the engine's numbers (not just that a figure
builds), that mandatory disclaimers are inside the figures, validation errors, determinism,
immutability and warning hygiene.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from core.returns import simple_returns
from ml.anomaly_detection import detect_anomalies_for_portfolio
from portfolio.portfolio_manager import compute_portfolio, correlation_matrix
from risk.risk_report import build_risk_report
from risk.stress_testing import run_stress_tests_from_prices
from simulation.monte_carlo import DISCLAIMER as MC_DISCLAIMER
from simulation.monte_carlo import run_monte_carlo
from strategies.backtester import run_backtest
from strategies.moving_average import MovingAverageCrossover
from visualization import charts as C

W = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


@pytest.fixture(scope="module")
def real():
    clean, _ = clean_prices(load_sample().prices)
    pr = compute_portfolio(clean, W)
    bh = compute_portfolio(clean, W, "buy_and_hold")
    return {
        "clean": clean,
        "pr": pr,
        "bh": bh,
        "report": build_risk_report(pr, rf_annual=0.04),
        "bt": run_backtest(clean, W, MovingAverageCrossover(20, 50, 1), 5, rf_annual=0.04),
        "mc": run_monte_carlo(pr.portfolio_returns, 10_000, 400, 252, 42),
        "st": run_stress_tests_from_prices(clean, W),
        "an": detect_anomalies_for_portfolio(pr),
    }


def _y(fig: go.Figure, i: int) -> np.ndarray:
    return np.asarray(fig.data[i].y, dtype="float64")


def _x(fig: go.Figure, i: int) -> np.ndarray:
    return np.asarray(fig.data[i].x)


def _annotation_text(fig: go.Figure) -> str:
    return " ".join(a.text or "" for a in fig.layout.annotations)


def _equity(n: int = 120, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(10_000 * np.cumprod(1 + rng.normal(0.0005, 0.01, n)), index=idx)


# ---------------------------------------------------------------------------
# Equity, drawdown, volatility
# ---------------------------------------------------------------------------
def test_equity_curve_plots_exact_values_and_names() -> None:
    a, b = _equity(seed=1), _equity(seed=2)
    fig = C.equity_curve_chart({"A": a, "B": b}, log_y=True)
    assert [t.name for t in fig.data] == ["A", "B"]
    np.testing.assert_array_equal(_y(fig, 0), a.to_numpy())
    np.testing.assert_array_equal(_y(fig, 1), b.to_numpy())
    assert fig.layout.yaxis.type == "log"
    assert fig.layout.xaxis.title.text == "Date" and fig.layout.yaxis.title.text
    assert fig.data[0].line.color == config.CHART_COLORS[0] and fig.data[1].line.color == config.CHART_COLORS[1]
    assert C.equity_curve_chart({"A": a}).layout.showlegend is False


def test_equity_curve_validation_and_no_mutation() -> None:
    a = _equity()
    before = a.copy(deep=True)
    C.equity_curve_chart({"A": a})
    pd.testing.assert_series_equal(a, before)
    with pytest.raises(ValueError, match="non-empty"):
        C.equity_curve_chart({})
    with pytest.raises(ValueError, match="non-empty"):
        C.equity_curve_chart([a])  # type: ignore[arg-type]
    bad = a.copy()
    bad.iloc[5] = 0.0
    with pytest.raises(ValueError, match="positive"):
        C.equity_curve_chart({"A": bad})
    bad.iloc[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        C.equity_curve_chart({"A": bad})
    with pytest.raises(ValueError, match="At most"):
        C.equity_curve_chart({f"S{i}": a for i in range(config.CHART_COLORS.__len__() + 1)})


def test_drawdown_chart_matches_independent_computation() -> None:
    eq = _equity(200, seed=3)
    fig = C.drawdown_chart(eq)
    v = eq.to_numpy()
    expected = v / np.maximum.accumulate(v) - 1.0
    np.testing.assert_allclose(_y(fig, 0), expected, atol=1e-15, rtol=0)
    i = int(np.argmin(expected))
    assert fig.data[1].name == "Max drawdown"
    assert _y(fig, 1)[0] == pytest.approx(expected[i], abs=1e-15)
    assert pd.Timestamp(_x(fig, 1)[0]) == eq.index[i]


def test_drawdown_chart_without_any_drawdown_has_no_marker() -> None:
    idx = pd.bdate_range("2022-01-03", periods=30)
    fig = C.drawdown_chart(pd.Series(np.linspace(100, 130, 30), index=idx))
    assert len(fig.data) == 1
    assert np.all(_y(fig, 0) == 0.0)


def test_rolling_volatility_chart_matches_brute_force() -> None:
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0, 0.01, 150), index=pd.bdate_range("2022-01-03", periods=150))
    fig = C.rolling_volatility_chart(r, windows=(21, 63))
    for k, w in enumerate((21, 63)):
        vals = r.to_numpy()
        expected = [np.std(vals[t - w + 1:t + 1], ddof=1) * math.sqrt(252) for t in range(w - 1, len(vals))]
        np.testing.assert_allclose(_y(fig, k), expected, atol=1e-13, rtol=0)
        assert fig.data[k].name == f"{w}-day"
    with pytest.raises(ValueError, match="longer"):
        C.rolling_volatility_chart(r, windows=(500,))
    with pytest.raises(ValueError, match="empty"):
        C.rolling_volatility_chart(r, windows=())


# ---------------------------------------------------------------------------
# Distribution, heatmap, weights
# ---------------------------------------------------------------------------
def test_return_distribution_marks_var_and_cvar_as_negative_returns(real) -> None:
    r, rep = real["pr"].portfolio_returns, real["report"]
    fig = C.return_distribution_chart(r, rep.var_95, rep.cvar_95)
    np.testing.assert_array_equal(np.asarray(fig.data[0].x), r.to_numpy())
    xs = sorted(s.x0 for s in fig.layout.shapes)
    assert xs == pytest.approx(sorted([-rep.var_95, -rep.cvar_95]), abs=1e-15)
    names = [t.name for t in fig.data[1:]]
    assert any(f"{rep.var_95:.2%}" in n for n in names) and any(f"{rep.cvar_95:.2%}" in n for n in names)
    assert fig.layout.xaxis.title.text == "Daily return"


def test_return_distribution_validation() -> None:
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100))
    assert C.return_distribution_chart(r).layout.showlegend is False
    with pytest.raises(ValueError, match="finite"):
        C.return_distribution_chart(r, var=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        C.return_distribution_chart(r, cvar=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bins"):
        C.return_distribution_chart(r, bins=2)


def test_correlation_heatmap_plots_exact_matrix_on_fixed_scale(real) -> None:
    corr = correlation_matrix(simple_returns(real["clean"], drop_first=True))
    fig = C.correlation_heatmap(corr)
    np.testing.assert_array_equal(np.asarray(fig.data[0].z), corr.to_numpy())
    assert (fig.data[0].zmin, fig.data[0].zmax, fig.data[0].zmid) == (-1.0, 1.0, 0.0)
    assert list(fig.data[0].x) == list(corr.columns)


def test_correlation_heatmap_validation() -> None:
    ok = pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["A", "B"])
    C.correlation_heatmap(ok)
    with pytest.raises(ValueError, match="non-empty"):
        C.correlation_heatmap(pd.DataFrame())
    with pytest.raises(ValueError, match="square"):
        C.correlation_heatmap(pd.DataFrame([[1.0, 0.3]], index=["A"], columns=["A", "B"]))
    with pytest.raises(ValueError, match="identical"):
        C.correlation_heatmap(pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["B", "A"]))
    bad = ok.copy()
    bad.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        C.correlation_heatmap(bad)
    bad = ok.copy()
    bad.iloc[0, 1] = 1.5
    with pytest.raises(ValueError, match="outside"):
        C.correlation_heatmap(bad)


def test_weights_chart_values_order_and_validation() -> None:
    fig = C.weights_chart({"A": 0.2, "B": 0.5, "C": 0.3})
    assert list(fig.data[0].y) == ["A", "C", "B"]  # ascending so the largest is drawn on top
    np.testing.assert_allclose(np.asarray(fig.data[0].x), [0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="empty"):
        C.weights_chart({})
    with pytest.raises(ValueError, match="non-negative"):
        C.weights_chart({"A": -0.1, "B": 1.1})
    with pytest.raises(ValueError, match="finite"):
        C.weights_chart({"A": float("nan"), "B": 1.0})


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def test_backtest_chart_plots_engine_numbers(real) -> None:
    bt = real["bt"]
    fig = C.backtest_chart(bt, log_y=True)
    assert len(fig.data) == 3
    np.testing.assert_array_equal(_y(fig, 0), bt.benchmark_equity.to_numpy())
    np.testing.assert_array_equal(_y(fig, 1), bt.strategy_equity.to_numpy())
    np.testing.assert_array_equal(_y(fig, 2), bt.positions.mean(axis=1).to_numpy())
    assert "SMA 20/50 (lag 1)" == fig.data[1].name
    assert fig.layout.yaxis.type == "log"
    assert "past performance" in _annotation_text(fig)
    with pytest.raises(ValueError, match="BacktestResult"):
        C.backtest_chart(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def test_fan_chart_uses_bands_and_even_deterministic_path_sample(real) -> None:
    mc = real["mc"]
    fig = C.monte_carlo_fan_chart(mc, n_sample_paths=10)
    sample_idx = np.linspace(0, mc.paths.shape[0] - 1, 10).astype(int)
    for k, row in enumerate(sample_idx):
        np.testing.assert_array_equal(_y(fig, k), mc.paths[row])
    named = {t.name: t for t in fig.data if t.name in ("Median",)}
    np.testing.assert_array_equal(np.asarray(named["Median"].y), mc.bands["p50"].to_numpy())
    assert fig.layout.shapes[0].y0 == mc.params["initial_investment"]
    assert MC_DISCLAIMER in _annotation_text(fig)
    assert C.monte_carlo_fan_chart(mc, 10).to_json() == fig.to_json()  # deterministic
    assert len(C.monte_carlo_fan_chart(mc, 0).data) == 5  # bands and median only
    assert len(C.monte_carlo_fan_chart(mc, 10**6).data) == mc.paths.shape[0] + 5
    for bad in (-1, 2.5, True):
        with pytest.raises(ValueError, match="n_sample_paths"):
            C.monte_carlo_fan_chart(mc, bad)  # type: ignore[arg-type]


def test_fan_chart_from_bands_validation() -> None:
    idx = range(5)
    ok = pd.DataFrame({c: np.linspace(1, 2, 5) for c in ["p5", "p25", "p50", "p75", "p95"]}, index=idx)
    C.fan_chart_from_bands(ok, 100.0)
    with pytest.raises(ValueError, match="columns"):
        C.fan_chart_from_bands(ok.drop(columns="p50"), 100.0)
    with pytest.raises(ValueError, match="2 rows"):
        C.fan_chart_from_bands(ok.iloc[:1], 100.0)
    bad = ok.copy()
    bad.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        C.fan_chart_from_bands(bad, 100.0)
    with pytest.raises(ValueError, match="MonteCarloResult"):
        C.monte_carlo_fan_chart(object())  # type: ignore[arg-type]


def test_terminal_chart_values_and_marker_legend(real) -> None:
    mc = real["mc"]
    fig = C.monte_carlo_terminal_chart(mc)
    np.testing.assert_array_equal(np.asarray(fig.data[0].x), mc.terminal_values)
    legend = [t.name for t in fig.data[1:]]
    assert f"Median: {mc.summary['terminal_median']:,.0f}" in legend
    assert f"5th pct: {mc.summary['terminal_p5']:,.0f}" in legend
    assert sorted(s.x0 for s in fig.layout.shapes) == pytest.approx(
        sorted([mc.params["initial_investment"], mc.summary["terminal_p5"], mc.summary["terminal_median"], mc.summary["terminal_p95"]])
    )
    assert MC_DISCLAIMER in _annotation_text(fig)
    with pytest.raises(ValueError, match="bins"):
        C.monte_carlo_terminal_chart(mc, bins=1)


# ---------------------------------------------------------------------------
# Stress tests
# ---------------------------------------------------------------------------
def test_stress_market_chart_matches_tables(real) -> None:
    st = real["st"]
    fig = C.stress_market_chart(st)
    order = st.market_shocks.sort_index(ascending=False)
    bars = [t for t in fig.data if isinstance(t, go.Bar)]
    assert [b.name for b in bars] == ["AAPL", "MSFT", "GOOGL", "NVDA"]  # SPY has zero weight and is skipped
    contrib = st.market_shock_contributions.sort_index(ascending=False)
    for b in bars:
        np.testing.assert_array_equal(np.asarray(b.y), contrib[b.name].to_numpy())
    total = fig.data[-1]
    np.testing.assert_array_equal(np.asarray(total.y), order["portfolio_return"].to_numpy())
    assert st.disclaimer in _annotation_text(fig)
    assert f"{st.portfolio_beta:.2f}" in fig.layout.title.text


def test_stress_vol_chart_matches_table(real) -> None:
    st = real["st"]
    fig = C.stress_vol_chart(st)
    np.testing.assert_array_equal(_y(fig, 0), st.vol_shocks["var"].to_numpy())
    np.testing.assert_array_equal(_y(fig, 1), st.vol_shocks["cvar"].to_numpy())
    assert list(fig.data[0].x) == ["1x", "1.5x", "2x", "3x"]
    assert st.disclaimer in _annotation_text(fig)


def test_stress_scenarios_chart_and_empty_state(real) -> None:
    st = real["st"]
    fig = C.stress_scenarios_chart(st)
    np.testing.assert_array_equal(_y(fig, 0), st.historical_scenarios["constant_weight_return"].to_numpy())
    np.testing.assert_array_equal(_y(fig, 1), st.historical_scenarios["buy_and_hold_return"].to_numpy())
    assert "Hindsight" in _annotation_text(fig)
    empty = run_stress_tests_from_prices(real["clean"], W, scenarios={})
    fig2 = C.stress_scenarios_chart(empty)
    assert len(fig2.data) == 0
    assert "No scenario window" in _annotation_text(fig2)
    for f in (C.stress_market_chart, C.stress_vol_chart, C.stress_scenarios_chart):
        with pytest.raises(ValueError, match="StressTestResult"):
            f(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Anomaly
# ---------------------------------------------------------------------------
def test_anomaly_chart_marks_exactly_the_flagged_days(real) -> None:
    an, r = real["an"], real["pr"].portfolio_returns
    fig = C.anomaly_chart(r, an)
    np.testing.assert_array_equal(_y(fig, 0), r.to_numpy())
    flagged = an.is_anomaly[an.is_anomaly].index
    assert list(pd.DatetimeIndex(_x(fig, 1))) == list(flagged)
    np.testing.assert_array_equal(_y(fig, 1), r.loc[flagged].to_numpy())
    np.testing.assert_array_equal(_y(fig, 2), an.scores.to_numpy())
    text = _annotation_text(fig)
    assert an.disclaimer in text and "in-sample" in text
    shifted = r.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="not in returns"):
        C.anomaly_chart(shifted, an)
    with pytest.raises(ValueError, match="AnomalyResult"):
        C.anomaly_chart(r, object())  # type: ignore[arg-type]


def test_anomaly_chart_states_out_of_sample_fit() -> None:
    from ml.anomaly_detection import detect_anomalies

    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, 400), index=pd.bdate_range("2021-01-04", periods=400))
    res = detect_anomalies(r, fit_end=r.index[250])
    assert f"fitted up to {r.index[250]:%Y-%m-%d}" in _annotation_text(C.anomaly_chart(r, res))


# ---------------------------------------------------------------------------
# Cross-cutting
# ---------------------------------------------------------------------------
def test_every_figure_serialises_has_title_and_axis_titles_and_no_warnings(real) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figs = [
            C.equity_curve_chart({"c": real["pr"].equity_curve, "b": real["bh"].equity_curve}),
            C.drawdown_chart(real["pr"].equity_curve),
            C.rolling_volatility_chart(real["pr"].portfolio_returns),
            C.return_distribution_chart(real["pr"].portfolio_returns, real["report"].var_95, real["report"].cvar_95),
            C.correlation_heatmap(correlation_matrix(simple_returns(real["clean"], drop_first=True))),
            C.weights_chart(W),
            C.backtest_chart(real["bt"]),
            C.monte_carlo_fan_chart(real["mc"]),
            C.monte_carlo_terminal_chart(real["mc"]),
            C.stress_market_chart(real["st"]),
            C.stress_vol_chart(real["st"]),
            C.stress_scenarios_chart(real["st"]),
            C.anomaly_chart(real["pr"].portfolio_returns, real["an"]),
        ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        fig.to_json()
        assert fig.layout.title.text
        if any(isinstance(t, go.Heatmap) for t in fig.data):
            continue  # categorical labels on both axes
        titled = [fig.layout[a].title.text for a in fig.layout if a.startswith(("xaxis", "yaxis"))]
        assert any(titled)  # at least the value axis is titled; category axes may be self-explanatory


def test_builders_do_not_mutate_engine_results(real) -> None:
    mc_paths = real["mc"].paths.copy()
    bands = real["mc"].bands.copy(deep=True)
    flagged = real["an"].flagged.copy(deep=True)
    shocks = real["st"].market_shocks.copy(deep=True)
    C.monte_carlo_fan_chart(real["mc"])
    C.monte_carlo_terminal_chart(real["mc"])
    C.anomaly_chart(real["pr"].portfolio_returns, real["an"])
    C.stress_market_chart(real["st"])
    np.testing.assert_array_equal(real["mc"].paths, mc_paths)
    pd.testing.assert_frame_equal(real["mc"].bands, bands)
    pd.testing.assert_frame_equal(real["an"].flagged, flagged)
    pd.testing.assert_frame_equal(real["st"].market_shocks, shocks)
