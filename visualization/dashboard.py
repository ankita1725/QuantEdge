"""Display helpers shared by the Streamlit pages (Phase 8 builds the pages on top of these).

Everything above the ``render_*`` functions is pure (no Streamlit import) so it can be unit
tested: number formatting, metric-card specifications and display-ready tables. The
``render_*`` functions import Streamlit lazily and only draw what they are given.

Conventions:
  - Percentages are stored as fractions and formatted here; ``NaN`` always displays as ``n/a``
    (never ``nan`` or ``inf``).
  - Each analysis shows its mandatory disclaimer next to its numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

import config
from ml.anomaly_detection import AnomalyResult
from risk.risk_report import RiskReport
from risk.stress_testing import StressTestResult
from simulation.monte_carlo import MonteCarloResult
from strategies.backtester import BacktestResult
from strategies.comparison import ComparisonResult

GENERAL_DISCLAIMER: str = (
    "QuantEdge is an educational and research tool only. It is not financial, investment, "
    "tax or legal advice. Historical data, simulations and backtests do not guarantee "
    "future performance."
)
BACKTEST_DISCLAIMER: str = "Backtest on historical data; past performance does not guarantee future results."
NA: str = "n/a"


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def _finite(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)) or x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def format_percent(x: Any, digits: int = 1, signed: bool = False) -> str:
    """Format a fraction as a percentage (``0.1234`` -> ``12.3%``); non-finite -> ``n/a``."""
    if not _finite(x):
        return NA
    return f"{float(x) * 100:{'+' if signed else ''}.{digits}f}%"


def format_ratio(x: Any, digits: int = 2) -> str:
    """Format a ratio such as Sharpe; non-finite -> ``n/a``."""
    return f"{float(x):.{digits}f}" if _finite(x) else NA


def format_money(x: Any, digits: int = 0) -> str:
    """Format a currency amount with thousands separators and a leading sign for negatives."""
    if not _finite(x):
        return NA
    v = float(x)
    return f"-${abs(v):,.{digits}f}" if v < 0 else f"${v:,.{digits}f}"


def format_date(x: Any) -> str:
    """Format a timestamp as ``YYYY-MM-DD``; missing -> ``n/a``."""
    if x is None or (not isinstance(x, (str, pd.Timestamp)) and pd.isna(x)):
        return NA
    try:
        return pd.Timestamp(x).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return NA


def format_month_year(x: Any) -> str:
    """Format a timestamp as ``Jan 2020`` (short enough for a metric card); missing -> ``n/a``."""
    if x is None or (not isinstance(x, (str, pd.Timestamp)) and pd.isna(x)):
        return NA
    try:
        return pd.Timestamp(x).strftime("%b %Y")
    except (ValueError, TypeError):
        return NA


# ---------------------------------------------------------------------------
# Metric cards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricCard:
    """One headline number: ``label``, display ``value`` and an optional ``help`` tooltip."""

    label: str
    value: str
    help: str | None = None


def risk_metric_cards(report: RiskReport) -> list[MetricCard]:
    """Headline cards for a :class:`RiskReport`."""
    if not isinstance(report, RiskReport):
        raise ValueError("report must be a RiskReport.")
    conf = f"{report.confidence:.0%}"
    return [
        MetricCard("Total return", format_percent(report.total_return, signed=True)),
        MetricCard("CAGR", format_percent(report.cagr, signed=True), "Compound annual growth rate over the sample."),
        MetricCard("Volatility", format_percent(report.annualised_volatility), "Annualised standard deviation of daily returns."),
        MetricCard("Sharpe", format_ratio(report.sharpe), f"Excess return per unit of volatility (risk-free rate {report.rf_annual:.1%})."),
        MetricCard("Sortino", format_ratio(report.sortino), "Like Sharpe but penalises downside deviation only."),
        MetricCard("Max drawdown", format_percent(report.max_drawdown), "Largest peak-to-trough fall of the equity curve."),
        MetricCard(f"VaR {conf} (1 day)", format_percent(report.var_95, 2), "Loss exceeded on only the worst 5% of days (historical)."),
        MetricCard(f"CVaR {conf} (1 day)", format_percent(report.cvar_95, 2), "Average loss on the days that breach VaR."),
    ]


def backtest_metric_cards(result: BacktestResult) -> dict[str, list[MetricCard]]:
    """Cards for the strategy and the buy-and-hold benchmark, side by side."""
    if not isinstance(result, BacktestResult):
        raise ValueError("result must be a BacktestResult.")
    m = result.metrics
    sr, br = result.strategy_report, result.benchmark_report
    v0 = float(result.params.get("initial_capital", result.strategy_equity.iloc[0]))
    strategy = [
        MetricCard("CAGR", format_percent(sr.cagr, signed=True)),
        MetricCard("Sharpe", format_ratio(sr.sharpe)),
        MetricCard("Max drawdown", format_percent(sr.max_drawdown)),
        MetricCard("Final value", format_money(result.strategy_equity.iloc[-1]), f"Starting from {format_money(v0)}."),
        MetricCard("Closed trades", str(int(m.get("n_trades", 0))), f"{int(m.get('n_open_trades', 0))} still open (excluded from win rate)."),
        MetricCard("Win rate", format_percent(m.get("win_rate"), 0), "Share of closed trades with a positive net return."),
        MetricCard("Time invested", format_percent(m.get("exposure"), 0), "Average share of assets held long."),
        MetricCard("Cost drag", format_percent(m.get("total_cost_drag"), 2), "Total return lost to transaction costs."),
    ]
    benchmark = [
        MetricCard("CAGR", format_percent(br.cagr, signed=True)),
        MetricCard("Sharpe", format_ratio(br.sharpe)),
        MetricCard("Max drawdown", format_percent(br.max_drawdown)),
        MetricCard("Final value", format_money(result.benchmark_equity.iloc[-1]), f"Starting from {format_money(v0)}."),
    ]
    return {"Strategy": strategy, "Buy and hold": benchmark}


def monte_carlo_metric_cards(result: MonteCarloResult) -> list[MetricCard]:
    """Headline cards for a :class:`MonteCarloResult`."""
    if not isinstance(result, MonteCarloResult):
        raise ValueError("result must be a MonteCarloResult.")
    s, p = result.summary, result.params
    horizon, n = int(p["horizon_days"]), int(p["n_simulations"])
    ci = s.get("drift_ci_95_annual")
    ci_text = f"{format_percent(ci[0], 0)} to {format_percent(ci[1], 0)}" if ci is not None and len(ci) == 2 else NA
    return [
        MetricCard("Median end value", format_money(s["terminal_median"]), f"Median of {n:,} simulated paths after {horizon} trading days."),
        MetricCard("5th percentile end value", format_money(s["terminal_p5"]),
                   "5% of simulated paths ended below this. Treats the estimated drift and volatility as known, "
                   "so it understates the real uncertainty."),
        MetricCard("95th percentile end value", format_money(s["terminal_p95"]),
                   "5% of simulated paths ended above this."),
        MetricCard("Chance of a loss", format_percent(s["probability_of_loss"]), "Share of paths ending below the starting value."),
        MetricCard("Expected shortfall 95%", format_percent(s["expected_shortfall_95"]), "Average loss across the worst 5% of paths."),
        MetricCard("Median max drawdown", format_percent(s["median_max_drawdown"], 0)),
        MetricCard("Implied yearly return", format_percent(s["implied_expected_annual_return"]),
                   "Expected annual return that the simulation assumes. Historical calibration on a hindsight sample is optimistic."),
        MetricCard("Drift 95% range", ci_text, "Parameter uncertainty of the annual drift estimate."),
    ]


# ---------------------------------------------------------------------------
# Display tables
# ---------------------------------------------------------------------------
def stress_display_tables(result: StressTestResult) -> dict[str, pd.DataFrame]:
    """Formatted (string) tables for the stress-test page."""
    if not isinstance(result, StressTestResult):
        raise ValueError("result must be a StressTestResult.")
    mk = result.market_shocks
    market = pd.DataFrame({
        "Market move": [format_percent(i, 0, signed=True) for i in mk.index],
        "Portfolio return": [format_percent(v, 1, signed=True) for v in mk["portfolio_return"]],
        "Value change": [format_money(v) for v in mk["value_change"]],
        "Ending value": [format_money(v) for v in mk["ending_value"]],
        "Asset hit -100% floor": ["yes" if f else "no" for f in mk["floor_binding"]],
    })
    vs = result.vol_shocks
    vol = pd.DataFrame({
        "Volatility multiplier": [f"{k:g}x" for k in vs.index],
        "Annualised volatility": [format_percent(v) for v in vs["annualised_volatility"]],
        "1-day VaR": [format_percent(v, 2) for v in vs["var"]],
        "1-day CVaR": [format_percent(v, 2) for v in vs["cvar"]],
        "Max drawdown": [format_percent(v) for v in vs["max_drawdown"]],
    })
    hs = result.historical_scenarios
    hist = pd.DataFrame({
        "Scenario": list(hs.index),
        "Window": [f"{format_date(s)} to {format_date(e)}" for s, e in zip(hs["start"], hs["end"])],
        "Trading days": [int(n) for n in hs["n_days"]],
        "Constant weight": [format_percent(v, 1, signed=True) for v in hs["constant_weight_return"]],
        "Buy and hold": [format_percent(v, 1, signed=True) for v in hs["buy_and_hold_return"]],
        "Max drawdown": [format_percent(v) for v in hs["max_drawdown"]],
    })
    bt = result.betas
    betas = pd.DataFrame({
        "Asset": list(bt.index),
        "Weight": [format_percent(v, 0) for v in bt["weight"]],
        "Beta": [format_ratio(v) for v in bt["beta"]],
        "R-squared": [format_ratio(v) for v in bt["r_squared"]],
    })
    ew = result.empirical_worst
    worst = pd.DataFrame({
        "Window": [f"{int(h)}-day" for h in ew.index],
        "Worst return": [format_percent(v, 1, signed=True) for v in ew["worst_return"]],
        "Window ends": [format_date(d) for d in ew["window_end"]],
    })
    return {"market": market, "volatility": vol, "historical": hist, "betas": betas, "worst": worst}


def comparison_display_table(result: ComparisonResult) -> pd.DataFrame:
    """Formatted strategy comparison table (strategies in the order given, benchmark last).

    Rows are never sorted or ranked: the order is the order the strategies were supplied in.
    """
    if not isinstance(result, ComparisonResult):
        raise ValueError("result must be a ComparisonResult.")
    t = result.table
    return pd.DataFrame({
        "Strategy": list(t.index),
        "Total return": [format_percent(v, 1, signed=True) for v in t["total_return"]],
        "CAGR": [format_percent(v, 1, signed=True) for v in t["cagr"]],
        "Volatility": [format_percent(v) for v in t["annualised_volatility"]],
        "Sharpe": [format_ratio(v) for v in t["sharpe"]],
        "Sortino": [format_ratio(v) for v in t["sortino"]],
        "Max drawdown": [format_percent(v) for v in t["max_drawdown"]],
        "Final value": [format_money(v) for v in t["final_value"]],
        "Closed trades": [NA if pd.isna(v) else str(int(v)) for v in t["n_trades"]],
        "Win rate": [format_percent(v, 0) for v in t["win_rate"]],
        "Time invested": [format_percent(v, 0) for v in t["exposure"]],
        "Cost drag": [format_percent(v, 2) for v in t["total_cost_drag"]],
    })


def rebased_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Prices rebased so every column starts at 100 (for comparing assets on one axis)."""
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame.")
    first = prices.iloc[0]
    if not np.isfinite(first.to_numpy(dtype="float64")).all() or (first <= 0).any():
        raise ValueError("The first row of prices must be finite and strictly positive.")
    return prices / first * 100.0


def asset_summary_display_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Format ``asset_return_summary`` output (total return, CAGR, volatility per asset)."""
    needed = {"total_return", "cagr", "annualised_volatility"}
    if not isinstance(summary, pd.DataFrame) or not needed <= set(summary.columns):
        raise ValueError(f"summary must be a DataFrame with columns {sorted(needed)}.")
    return pd.DataFrame({
        "Asset": [str(a) for a in summary.index],
        "Total return": [format_percent(v, 1, signed=True) for v in summary["total_return"]],
        "CAGR": [format_percent(v, 1, signed=True) for v in summary["cagr"]],
        "Volatility": [format_percent(v) for v in summary["annualised_volatility"]],
    })


def correlation_pairs_display_table(pairs: Sequence[tuple[str, str, float]]) -> pd.DataFrame:
    """Format ``(asset_a, asset_b, correlation)`` tuples."""
    return pd.DataFrame({
        "Asset A": [a for a, _, _ in pairs],
        "Asset B": [b for _, b, _ in pairs],
        "Correlation": [format_ratio(c) for _, _, c in pairs],
    }, columns=["Asset A", "Asset B", "Correlation"])


def trades_display_table(result: BacktestResult, last: int = 100) -> pd.DataFrame:
    """The most recent ``last`` trades of a backtest (closed and open), formatted for display."""
    if not isinstance(result, BacktestResult):
        raise ValueError("result must be a BacktestResult.")
    if isinstance(last, bool) or not isinstance(last, int) or last < 1:
        raise ValueError(f"last must be a positive integer, got {last!r}.")
    t = result.trades.tail(last)
    return pd.DataFrame({
        "Asset": [str(a) for a in t["asset"]],
        "Entry": [format_date(d) for d in t["entry_date"]],
        "Exit": ["open" if bool(o) else format_date(d) for d, o in zip(t["exit_date"], t["open"])],
        "Entry price": [format_money(v, 2) for v in t["entry_price"]],
        "Exit price": [format_money(v, 2) for v in t["exit_price"]],
        "Gross return": [format_percent(v, 1, signed=True) for v in t["gross_return"]],
        "Net return": [format_percent(v, 1, signed=True) for v in t["net_return"]],
        "Days held": [int(n) for n in t["bars_held"]],
    })


def anomaly_display_table(result: AnomalyResult, top: int = 20) -> pd.DataFrame:
    """Top flagged days by anomaly score, formatted for display."""
    if not isinstance(result, AnomalyResult):
        raise ValueError("result must be an AnomalyResult.")
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError(f"top must be a positive integer, got {top!r}.")
    f = result.flagged.head(top)
    return pd.DataFrame({
        "Date": [format_date(d) for d in f.index],
        "Return": [format_percent(v, 2, signed=True) for v in f["return"]],
        "Z-score": [format_ratio(v, 1) for v in f["zscore"]],
        "Window volatility": [format_percent(v, 2) for v in f["rolling_vol"]],
        "Drawdown": [format_percent(v) for v in f["drawdown"]],
        "Score": [format_ratio(v, 3) for v in f["anomaly_score"]],
    })


def runs_display_table(runs: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Saved-run headers (from ``Database.list_runs``) as a display table."""
    cols = ["ID", "Kind", "Label", "Saved (UTC)"]
    if not runs:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame({
        "ID": [int(r["id"]) for r in runs],
        "Kind": [str(r["kind"]).replace("_", " ") for r in runs],
        "Label": [r.get("label", "") or "" for r in runs],
        "Saved (UTC)": [str(r["created_at"])[:19].replace("T", " ") for r in runs],
    })


def portfolio_display_table(portfolios: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Saved portfolios (from ``Database.list_portfolios``) as a display table."""
    cols = ["ID", "Name", "Mode", "Capital", "Weights"]
    if not portfolios:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame({
        "ID": [int(p["id"]) for p in portfolios],
        "Name": [p["name"] for p in portfolios],
        "Mode": [str(p["mode"]).replace("_", " ") for p in portfolios],
        "Capital": [format_money(p["initial_capital"]) for p in portfolios],
        "Weights": [", ".join(f"{a} {format_percent(w, 0)}" for a, w in p["weights"].items() if w > 0) for p in portfolios],
    })


# ---------------------------------------------------------------------------
# Streamlit renderers (lazy import)
# ---------------------------------------------------------------------------
def render_metric_cards(cards: Sequence[MetricCard], columns: int = 4) -> None:
    """Draw cards in a grid with ``st.metric``."""
    import streamlit as st

    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 1:
        raise ValueError(f"columns must be a positive integer, got {columns!r}.")
    for start in range(0, len(cards), columns):
        row = cards[start:start + columns]
        for col, card in zip(st.columns(columns), row):
            col.metric(card.label, card.value, help=card.help, border=True)


def render_warnings(messages: Sequence[str], title: str = "Notes on this result") -> None:
    """Show collected warnings in one collapsed expander (nothing is drawn when empty)."""
    import streamlit as st

    if not messages:
        return
    with st.expander(f"{title} ({len(messages)})"):
        for m in messages:
            st.markdown(f"- {m}")


def render_disclaimer(text: str = GENERAL_DISCLAIMER) -> None:
    """Show a disclaimer as a small caption."""
    import streamlit as st

    st.caption(text)


def render_figure(fig: Any) -> None:
    """Draw a Plotly figure at full width.

    ``theme=None`` keeps the colours the chart builders set (dark text on a white plot area).
    With Streamlit's default theme override, a dark-mode browser turns the axis text light grey
    on that white background, which makes it nearly unreadable.
    """
    import streamlit as st

    st.plotly_chart(fig, theme=None)


def scalar_display_table(values: dict[str, Any], max_chars: int = 90) -> pd.DataFrame:
    """Two-column ``Item``/``Value`` table of stored results, for reading (display only).

    Floats are shown with 4 significant digits, missing values as ``n/a`` and nested values as short
    JSON. The stored numbers are never changed.
    """
    rows = []
    for name, v in values.items():
        if isinstance(v, (bool, np.bool_)):
            text = "yes" if v else "no"
        elif isinstance(v, (int, np.integer)):
            text = f"{int(v):,}"
        elif isinstance(v, (float, np.floating)):
            text = NA if not math.isfinite(float(v)) else f"{float(v):.4g}"
        elif v is None:
            text = NA
        elif isinstance(v, str):
            text = v
        else:
            text = json.dumps(v, default=str)
        if len(text) > max_chars:
            text = text[: max_chars - 1] + "…"
        rows.append({"Item": str(name).replace("_", " "), "Value": text})
    return pd.DataFrame(rows, columns=["Item", "Value"])


def render_table(df: pd.DataFrame) -> None:
    """Draw a display table without its index."""
    import streamlit as st

    st.dataframe(df, hide_index=True)
