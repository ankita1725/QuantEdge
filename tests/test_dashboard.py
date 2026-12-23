"""Unit tests for Phase 7 dashboard display helpers (visualization.dashboard).

Formatting is tested on edge cases; cards and tables are tested against the engine's own numbers.
The ``render_*`` helpers are run with Streamlit's headless AppTest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.data_loader import load_sample
from core.preprocessing import clean_prices
from database.db import Database
from ml.anomaly_detection import detect_anomalies_for_portfolio
from portfolio.portfolio_manager import compute_portfolio
from risk.risk_report import build_risk_report
from risk.stress_testing import run_stress_tests_from_prices
from simulation.monte_carlo import run_monte_carlo
from strategies.backtester import run_backtest
from strategies.moving_average import MovingAverageCrossover
from visualization import dashboard as D

W = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


@pytest.fixture(scope="module")
def real():
    clean, _ = clean_prices(load_sample().prices)
    pr = compute_portfolio(clean, W)
    return {
        "pr": pr,
        "report": build_risk_report(pr, rf_annual=0.04),
        "bt": run_backtest(clean, W, MovingAverageCrossover(20, 50, 1), 5, rf_annual=0.04),
        "mc": run_monte_carlo(pr.portfolio_returns, 10_000, 300, 252, 42),
        "st": run_stress_tests_from_prices(clean, W),
        "an": detect_anomalies_for_portfolio(pr),
    }


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -float("inf"), "x", True])
def test_formatters_return_na_for_missing_or_invalid(bad) -> None:
    assert D.format_percent(bad) == D.NA == "n/a"
    assert D.format_ratio(bad) == D.NA
    assert D.format_money(bad) == D.NA


def test_formatters_values() -> None:
    assert D.format_percent(0.1236) == "12.4%"
    assert D.format_percent(0.1236, digits=2) == "12.36%"
    assert D.format_percent(0.05, signed=True) == "+5.0%"
    assert D.format_percent(-0.5, digits=0) == "-50%"
    assert D.format_percent(0.0) == "0.0%"
    assert D.format_percent(np.float64(0.1)) == "10.0%"
    assert D.format_ratio(1.23456) == "1.23"
    assert D.format_money(12890.4) == "$12,890"
    assert D.format_money(-5) == "-$5"
    assert D.format_money(1234.567, digits=2) == "$1,234.57"
    assert D.format_date(pd.Timestamp("2024-03-01 13:30")) == "2024-03-01"
    assert D.format_date(None) == D.NA and D.format_date(pd.NaT) == D.NA
    assert D.format_month_year(pd.Timestamp("2024-03-01 13:30")) == "Mar 2024"
    assert D.format_month_year(None) == D.NA and D.format_month_year(pd.NaT) == D.NA


def test_format_percent_does_not_confuse_numpy_bool() -> None:
    assert D.format_percent(np.bool_(True)) == D.NA


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def _by_label(cards):
    return {c.label: c for c in cards}


def test_risk_cards_use_report_values(real) -> None:
    rep = real["report"]
    cards = _by_label(D.risk_metric_cards(rep))
    assert cards["Sharpe"].value == D.format_ratio(rep.sharpe)
    assert cards["Sortino"].value == D.format_ratio(rep.sortino)
    assert cards["Max drawdown"].value == D.format_percent(rep.max_drawdown)
    assert cards["Volatility"].value == D.format_percent(rep.annualised_volatility)
    assert cards["VaR 95% (1 day)"].value == D.format_percent(rep.var_95, 2)
    assert cards["CVaR 95% (1 day)"].value == D.format_percent(rep.cvar_95, 2)
    assert cards["CAGR"].value.startswith(("+", "-"))
    for c in cards.values():
        assert isinstance(c, D.MetricCard) and c.value and c.label
    with pytest.raises(ValueError, match="RiskReport"):
        D.risk_metric_cards(object())  # type: ignore[arg-type]


def test_backtest_cards_split_strategy_and_benchmark(real) -> None:
    bt = real["bt"]
    cards = D.backtest_metric_cards(bt)
    assert set(cards) == {"Strategy", "Buy and hold"}
    s, b = _by_label(cards["Strategy"]), _by_label(cards["Buy and hold"])
    assert s["Sharpe"].value == D.format_ratio(bt.strategy_report.sharpe)
    assert b["Sharpe"].value == D.format_ratio(bt.benchmark_report.sharpe)
    assert s["Final value"].value == D.format_money(bt.strategy_equity.iloc[-1])
    assert b["Final value"].value == D.format_money(bt.benchmark_equity.iloc[-1])
    assert s["Closed trades"].value == str(int(bt.metrics["n_trades"]))
    assert set(b) <= set(s)
    with pytest.raises(ValueError, match="BacktestResult"):
        D.backtest_metric_cards(object())  # type: ignore[arg-type]


def test_monte_carlo_cards_match_summary(real) -> None:
    mc = real["mc"]
    cards = _by_label(D.monte_carlo_metric_cards(mc))
    assert cards["Median end value"].value == D.format_money(mc.summary["terminal_median"])
    assert cards["Chance of a loss"].value == D.format_percent(mc.summary["probability_of_loss"])
    assert cards["5th percentile end value"].value == D.format_money(mc.summary["terminal_p5"])
    assert cards["95th percentile end value"].value == D.format_money(mc.summary["terminal_p95"])
    # every card value must be short enough for a metric tile (long values are cut off with an ellipsis)
    assert all(len(c.value) <= 12 for c in cards.values()), [c.value for c in cards.values()]
    assert cards["Expected shortfall 95%"].value == D.format_percent(mc.summary["expected_shortfall_95"])
    with pytest.raises(ValueError, match="MonteCarloResult"):
        D.monte_carlo_metric_cards(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def test_stress_display_tables_are_formatted_strings(real) -> None:
    st = real["st"]
    t = D.stress_display_tables(st)
    assert set(t) == {"market", "volatility", "historical", "betas", "worst"}
    assert len(t["market"]) == len(st.market_shocks) and len(t["volatility"]) == len(st.vol_shocks)
    assert len(t["historical"]) == len(st.historical_scenarios)
    for df in t.values():
        assert isinstance(df, pd.DataFrame) and len(df) > 0
        for c in df.columns:
            expected = int if c == "Trading days" else str
            assert df[c].map(lambda v, e=expected: isinstance(v, e)).all(), c
    assert t["market"]["Market move"].tolist()[0].startswith("-")
    assert t["volatility"]["Volatility multiplier"].tolist()[0] == f"{st.vol_shocks.index[0]:g}x"
    assert set(t["betas"]["Asset"]) == set(st.betas.index)
    with pytest.raises(ValueError, match="StressTestResult"):
        D.stress_display_tables(object())  # type: ignore[arg-type]


def test_anomaly_table_is_sorted_by_score_and_capped(real) -> None:
    an = real["an"]
    tbl = D.anomaly_display_table(an, top=5)
    assert len(tbl) == 5
    top = an.flagged.sort_values("anomaly_score", ascending=False).head(5)
    assert [str(i)[:10] for i in tbl["Date"]] == [d.strftime("%Y-%m-%d") for d in top.index]
    assert len(D.anomaly_display_table(an, top=10_000)) == len(an.flagged)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="top"):
            D.anomaly_display_table(an, top=bad)  # type: ignore[arg-type]


def test_portfolio_and_runs_tables_from_database(real) -> None:
    with Database(":memory:") as db:
        assert D.portfolio_display_table(db.list_portfolios()).empty
        assert D.runs_display_table(db.list_runs()).empty
        pid = db.save_portfolio("Core", W, initial_capital=20_000)
        db.save_risk_report(real["report"], pid, label="r1")
        db.save_monte_carlo(real["mc"], pid)
        p = D.portfolio_display_table(db.list_portfolios())
        r = D.runs_display_table(db.list_runs())
    assert len(p) == 1 and "Core" in p.to_string() and "$20,000" in p.to_string()
    assert len(r) == 2 and "r1" in r.to_string() and "monte carlo" in r.to_string()
    # no raw JSON / payload leaks into the display table
    assert "results" not in " ".join(map(str, r.columns)).lower()


# ---------------------------------------------------------------------------
# Disclaimers
# ---------------------------------------------------------------------------
def test_disclaimer_constants_are_present() -> None:
    assert "not investment advice" in D.GENERAL_DISCLAIMER.lower() or "educational" in D.GENERAL_DISCLAIMER.lower()
    assert "past performance" in D.BACKTEST_DISCLAIMER.lower()


# ---------------------------------------------------------------------------
# Streamlit render helpers (headless)
# ---------------------------------------------------------------------------
def test_render_helpers_run_in_streamlit_without_exceptions() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def app() -> None:
        import pandas as pd

        from visualization import charts, dashboard

        cards = [dashboard.MetricCard("A", "1.00", "help a"), dashboard.MetricCard("B", "n/a", "")]
        dashboard.render_metric_cards(cards)
        dashboard.render_warnings(["careful"])
        dashboard.render_warnings([])
        dashboard.render_disclaimer("Model-based scenarios, not predictions.")
        dashboard.render_figure(charts.weights_chart({"A": 0.5, "B": 0.5}))
        dashboard.render_table(pd.DataFrame({"x": ["1"]}))
        dashboard.render_table(pd.DataFrame())

    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.metric) == 2
    assert [e.label for e in at.expander] == ["Notes on this result (1)"]  # nothing drawn for empty warnings
    assert any("careful" in m.value for m in at.markdown)
    assert [c.value for c in at.caption] == ["Model-based scenarios, not predictions."]


def test_render_figure_disables_streamlit_theme_override(monkeypatch) -> None:
    """Regression: with the default theme a dark-mode browser drew light-grey axis text on the white chart."""
    st = pytest.importorskip("streamlit")
    from visualization import charts

    calls = []
    monkeypatch.setattr(st, "plotly_chart", lambda fig, **kw: calls.append(kw))
    D.render_figure(charts.weights_chart({"A": 1.0}))
    assert calls == [{"theme": None}]


def test_scalar_display_table_rounds_for_display_only() -> None:
    src = {"total_return": 4.937585558640376, "n_observations": 1506, "ok": True, "gap": float("nan"),
           "missing": None, "mode": "constant_weight", "nested": {"a": [1, 2]}, "long": "x" * 200}
    t = D.scalar_display_table(src)
    assert list(t.columns) == ["Item", "Value"]
    v = dict(zip(t["Item"], t["Value"]))
    assert v["total return"] == "4.938" and v["n observations"] == "1,506" and v["ok"] == "yes"
    assert v["gap"] == D.NA and v["missing"] == D.NA and v["mode"] == "constant_weight"
    assert v["nested"] == '{"a": [1, 2]}' and len(v["long"]) == 90 and v["long"].endswith("…")
    assert src["total_return"] == 4.937585558640376  # input untouched
