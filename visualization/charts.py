"""Plotly chart builders (pure functions: data in, ``plotly.graph_objects.Figure`` out).

Rules (``docs/methodology.md`` Section 15):
  - Charts only draw numbers that the engine computed; nothing is smoothed, simulated or
    estimated here. The one exception is the sampled Monte Carlo paths, which are a
    deterministic, evenly spaced subset of the simulated paths (no new randomness).
  - Inputs are never mutated and no function calls ``show`` or writes files.
  - Every figure has a title and axis titles; percentages are plotted as fractions and
    formatted with ``tickformat``; one y-axis per panel.
  - Charts of model output carry the mandatory disclaimer inside the figure so it travels
    with any export or screenshot.
  - Categorical series use ``config.CHART_COLORS`` in fixed order.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from ml.anomaly_detection import AnomalyResult
from risk import _validate_numeric_series
from risk.drawdown import drawdown_series
from risk.stress_testing import StressTestResult
from risk.volatility import rolling_volatility
from simulation.monte_carlo import DISCLAIMER as MC_DISCLAIMER
from simulation.monte_carlo import MonteCarloResult
from strategies.backtester import BacktestResult

_C = config.CHART_COLORS
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"
_INK = "#4d4d4d"
_FONT = dict(family="Inter, Arial, sans-serif", size=13, color=_INK)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _color(i: int) -> str:
    if i >= len(_C):
        raise ValueError(
            f"At most {len(_C)} categorical series are supported; got index {i}. "
            "Fold the rest into an 'Other' series or use small multiples."
        )
    return _C[i]


def _base_layout(
    fig: go.Figure,
    title: str,
    x_title: str | None,
    y_title: str | None,
    y_format: str | None = None,
    height: int = config.CHART_HEIGHT,
    note: str | None = None,
    legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16, color="#1a1a1a")),
        template="plotly_white",
        font=_FONT,
        height=height,
        margin=dict(l=64, r=24, t=64, b=104 if note else 48),
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    fig.update_xaxes(title_text=x_title, showgrid=False, linecolor=_AXIS, zeroline=False)
    fig.update_yaxes(
        title_text=y_title, gridcolor=_GRID, linecolor=_AXIS, zeroline=False,
        **({"tickformat": y_format} if y_format else {}),
    )
    if note:
        fig.add_annotation(
            text=note, xref="paper", yref="paper", x=0.0, y=0.0, yshift=-70,
            xanchor="left", yanchor="top", showarrow=False, align="left",
            font=dict(size=11, color="#666666"),
        )
    return fig


def _add_marker_lines(fig: go.Figure, marks: Sequence[tuple[float, str, str, str]]) -> None:
    """Vertical reference lines whose names and values live in the legend (no label collisions)."""
    for x, name, color, dash in marks:
        fig.add_vline(x=float(x), line=dict(color=color, width=2, dash=dash))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines", name=name,
            line=dict(color=color, width=2, dash=dash), hoverinfo="skip",
        ))


def _check_series(s: Any, name: str, *, positive: bool = False, min_length: int = 1) -> pd.Series:
    return _validate_numeric_series(s, name=name, min_length=min_length, strictly_positive=positive)


def _label(name: Any) -> str:
    return str(name)


def _empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color="#666666"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, title, None, None, legend=False, height=260)


# ---------------------------------------------------------------------------
# Portfolio & risk charts
# ---------------------------------------------------------------------------
def equity_curve_chart(
    curves: Mapping[str, pd.Series],
    title: str = "Equity curves",
    log_y: bool = False,
    value_label: str = "Portfolio value ($)",
) -> go.Figure:
    """Line chart of one or more equity curves (strictly positive Series)."""
    if not isinstance(curves, Mapping) or not curves:
        raise ValueError("curves must be a non-empty mapping of name -> equity Series.")
    fig = go.Figure()
    for i, (name, ser) in enumerate(curves.items()):
        s = _check_series(ser, f"curves[{name!r}]", positive=True)
        fig.add_trace(go.Scatter(
            x=s.index, y=s.to_numpy(dtype="float64"), mode="lines", name=_label(name),
            line=dict(color=_color(i), width=2),
            hovertemplate="%{y:,.0f}",
        ))
    _base_layout(fig, title, "Date", value_label, y_format=",.0f", legend=len(curves) > 1)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def drawdown_chart(equity: pd.Series, title: str = "Drawdown from running peak") -> go.Figure:
    """Area chart of ``V_t / max(V) - 1`` with the maximum drawdown marked."""
    eq = _check_series(equity, "equity", positive=True)
    dd = drawdown_series(eq)
    trough = dd.idxmin()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.to_numpy(dtype="float64"), mode="lines", name="Drawdown",
        line=dict(color=_C[1], width=1.5), fill="tozeroy", fillcolor="rgba(244,114,48,0.12)",
        hovertemplate="%{y:.1%}",
    ))
    if float(dd.min()) < 0.0:
        fig.add_trace(go.Scatter(
            x=[trough], y=[float(dd.min())], mode="markers+text", name="Max drawdown",
            marker=dict(color=_C[1], size=9, line=dict(color="#ffffff", width=2)),
            text=[f"{float(dd.min()):.1%}"], textposition="bottom center",
            hovertemplate="%{x|%Y-%m-%d}: %{y:.1%}",
        ))
    _base_layout(fig, title, "Date", "Drawdown", y_format=".0%", legend=False)
    return fig


def rolling_volatility_chart(
    returns: pd.Series,
    windows: Sequence[int] = (21, 63),
    title: str = "Rolling annualised volatility",
) -> go.Figure:
    """Line chart of trailing rolling volatility for one or more window lengths."""
    r = _check_series(returns, "returns", min_length=2)
    if not windows:
        raise ValueError("windows cannot be empty.")
    fig = go.Figure()
    for i, w in enumerate(windows):
        vol = rolling_volatility(r, window=w).dropna()
        if vol.empty:
            raise ValueError(f"window={w} is longer than the {len(r)} available returns.")
        fig.add_trace(go.Scatter(
            x=vol.index, y=vol.to_numpy(dtype="float64"), mode="lines", name=f"{w}-day",
            line=dict(color=_color(i), width=2), hovertemplate="%{y:.1%}",
        ))
    return _base_layout(fig, title, "Date", "Annualised volatility", y_format=".0%")


def return_distribution_chart(
    returns: pd.Series,
    var: float | None = None,
    cvar: float | None = None,
    confidence: float = config.VAR_CONFIDENCE,
    bins: int = 50,
    title: str = "Distribution of daily returns",
) -> go.Figure:
    """Histogram of daily returns with optional VaR / CVaR markers (positive loss fractions)."""
    r = _check_series(returns, "returns", min_length=2)
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 5:
        raise ValueError(f"bins must be an integer >= 5, got {bins!r}.")
    fig = go.Figure(go.Histogram(
        x=r.to_numpy(dtype="float64"), nbinsx=bins, name="Daily returns",
        marker=dict(color=_C[0], line=dict(color="#ffffff", width=1)), opacity=0.9,
        hovertemplate="%{x:.2%}: %{y} days", showlegend=False,
    ))
    conf = f"{confidence:.0%}"
    marks: list[tuple[float, str, str, str]] = []
    for value, name, color, dash in ((var, f"VaR {conf}", _C[1], "dash"), (cvar, f"CVaR {conf}", _C[7], "dot")):
        if value is None:
            continue
        if not isinstance(value, (int, float, np.floating)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}.")
        marks.append((-float(value), f"{name}: {float(value):.2%} loss", color, dash))
    _add_marker_lines(fig, marks)
    _base_layout(fig, title, "Daily return", "Number of days", y_format=None, legend=bool(marks))
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(hovermode="closest", bargap=0.02)
    return fig


def correlation_heatmap(corr: pd.DataFrame, title: str = "Correlation of daily returns") -> go.Figure:
    """Heatmap of a correlation matrix on a fixed ``[-1, 1]`` diverging scale."""
    if not isinstance(corr, pd.DataFrame) or corr.empty:
        raise ValueError("corr must be a non-empty DataFrame.")
    if corr.shape[0] != corr.shape[1] or list(corr.index) != list(corr.columns):
        raise ValueError("corr must be square with identical row and column labels.")
    z = corr.to_numpy(dtype="float64")
    if not np.isfinite(z).all():
        raise ValueError("corr contains NaN or infinite values.")
    if (np.abs(z) > 1.0 + 1e-9).any():
        raise ValueError("corr contains values outside [-1, 1].")
    labels = [str(c) for c in corr.columns]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=-1.0, zmax=1.0, zmid=0.0,
        colorscale=[[0.0, "#257de0"], [0.5, "#efefef"], [1.0, "#ec4647"]],
        text=np.round(z, 2), texttemplate="%{text:.2f}", textfont=dict(size=12),
        colorbar=dict(title="Correlation", thickness=12),
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
    ))
    _base_layout(fig, title, None, None, legend=False, height=max(320, 70 * len(labels) + 140))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(hovermode="closest")
    return fig


def weights_chart(weights: Mapping[str, float] | pd.Series, title: str = "Portfolio weights") -> go.Figure:
    """Horizontal bar chart of long-only weights, largest first."""
    ser = pd.Series(dict(weights) if not isinstance(weights, pd.Series) else weights, dtype="float64")
    if ser.empty:
        raise ValueError("weights cannot be empty.")
    if not np.isfinite(ser.to_numpy()).all() or (ser < 0).any():
        raise ValueError("weights must be finite and non-negative.")
    ser = ser.sort_values(ascending=True, kind="mergesort")
    fig = go.Figure(go.Bar(
        x=ser.to_numpy(), y=[str(i) for i in ser.index], orientation="h",
        marker=dict(color=_C[0]), text=[f"{v:.1%}" for v in ser], textposition="outside",
        hovertemplate="%{y}: %{x:.2%}<extra></extra>", cliponaxis=False,
    ))
    _base_layout(fig, title, "Weight", None, legend=False, height=max(260, 44 * len(ser) + 120))
    fig.update_xaxes(tickformat=".0%", range=[0, max(0.05, float(ser.max()) * 1.2)])
    fig.update_layout(hovermode="closest")
    return fig


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def backtest_chart(result: BacktestResult, log_y: bool = False) -> go.Figure:
    """Two panels: strategy vs buy-and-hold equity, and the share of assets held long."""
    if not isinstance(result, BacktestResult):
        raise ValueError("result must be a BacktestResult.")
    p = result.params
    strat = f"SMA {p.get('short_window', '?')}/{p.get('long_window', '?')} (lag {p.get('execution_lag', '?')})"
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    for i, (name, ser) in enumerate((("Buy and hold", result.benchmark_equity), (strat, result.strategy_equity))):
        s = _check_series(ser, name, positive=True)
        fig.add_trace(go.Scatter(
            x=s.index, y=s.to_numpy(dtype="float64"), mode="lines", name=name,
            line=dict(color=_color(i), width=2), hovertemplate="%{y:,.0f}",
        ), row=1, col=1)
    exposure = result.positions.mean(axis=1)
    fig.add_trace(go.Scatter(
        x=exposure.index, y=exposure.to_numpy(dtype="float64"), mode="lines", name="Share of assets long",
        line=dict(color=_C[2], width=1, shape="hv"), fill="tozeroy", fillcolor="rgba(0,184,148,0.15)",
        hovertemplate="%{y:.0%}",
    ), row=2, col=1)
    _base_layout(
        fig, "Moving-average strategy vs buy and hold", None, None,
        height=520, note="Backtest on historical data; past performance does not guarantee future results.",
    )
    fig.update_yaxes(title_text="Portfolio value ($)", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(title_text="Exposure", tickformat=".0%", range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    if log_y:
        fig.update_yaxes(type="log", row=1, col=1)
    return fig


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def fan_chart_from_bands(
    bands: pd.DataFrame,
    initial_value: float,
    sample_paths: np.ndarray | None = None,
    title: str = "Monte Carlo scenario fan",
) -> go.Figure:
    """Percentile fan (5-95 and 25-75 bands plus median) from a bands table.

    Works from saved results too, because it needs only the bands DataFrame.
    """
    need = ["p5", "p25", "p50", "p75", "p95"]
    if not isinstance(bands, pd.DataFrame) or any(c not in bands.columns for c in need):
        raise ValueError(f"bands must be a DataFrame with columns {need}.")
    if len(bands) < 2:
        raise ValueError("bands must contain at least 2 rows.")
    if not np.isfinite(bands[need].to_numpy(dtype="float64")).all():
        raise ValueError("bands contains NaN or infinite values.")
    x = bands.index.to_numpy()
    fig = go.Figure()
    if sample_paths is not None:
        for k, path in enumerate(sample_paths):
            fig.add_trace(go.Scatter(
                x=x, y=path, mode="lines", line=dict(color="rgba(135,135,135,0.28)", width=0.8),
                showlegend=False, hoverinfo="skip", name=f"path {k}",
            ))
    fig.add_trace(go.Scatter(x=x, y=bands["p95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=bands["p5"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.12)", name="5th to 95th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=bands["p75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=bands["p25"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.25)", name="25th to 75th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=bands["p50"], mode="lines", name="Median",
                             line=dict(color=_C[0], width=2.5), hovertemplate="%{y:,.0f}"))
    fig.add_hline(y=float(initial_value), line=dict(color=_INK, width=1.5, dash="dash"),
                  annotation_text="Starting value", annotation_position="bottom right",
                  annotation_font=dict(size=11, color=_INK))
    _base_layout(fig, title, "Trading days ahead", "Portfolio value ($)", y_format=",.0f", note=MC_DISCLAIMER)
    return fig


def monte_carlo_fan_chart(
    result: MonteCarloResult,
    n_sample_paths: int = config.MC_FAN_SAMPLE_PATHS,
    title: str = "Monte Carlo scenario fan",
) -> go.Figure:
    """Fan chart for a :class:`MonteCarloResult` with a deterministic, evenly spaced path sample."""
    if not isinstance(result, MonteCarloResult):
        raise ValueError("result must be a MonteCarloResult.")
    if isinstance(n_sample_paths, bool) or not isinstance(n_sample_paths, int) or n_sample_paths < 0:
        raise ValueError(f"n_sample_paths must be an integer >= 0, got {n_sample_paths!r}.")
    paths = result.paths
    k = min(n_sample_paths, paths.shape[0])
    sample = paths[np.linspace(0, paths.shape[0] - 1, k).astype(int)] if k > 0 else None
    v0 = float(result.params.get("initial_investment", paths[0, 0]))
    return fan_chart_from_bands(result.bands, v0, sample, title)


def monte_carlo_terminal_chart(
    result: MonteCarloResult,
    bins: int = 50,
    title: str = "Distribution of simulated terminal value",
) -> go.Figure:
    """Histogram of terminal values with p5, median and p95 markers and the starting value."""
    if not isinstance(result, MonteCarloResult):
        raise ValueError("result must be a MonteCarloResult.")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 5:
        raise ValueError(f"bins must be an integer >= 5, got {bins!r}.")
    t = result.terminal_values
    s = result.summary
    fig = go.Figure(go.Histogram(
        x=t, nbinsx=bins, name="Simulated terminal values",
        marker=dict(color=_C[0], line=dict(color="#ffffff", width=1)), opacity=0.9,
        hovertemplate="%{x:,.0f}: %{y} paths", showlegend=False,
    ))
    v0 = float(result.params.get("initial_investment", result.paths[0, 0]))
    _add_marker_lines(fig, (
        (v0, f"Start: {v0:,.0f}", _INK, "dash"),
        (s["terminal_p5"], f"5th pct: {float(s['terminal_p5']):,.0f}", _C[1], "dot"),
        (s["terminal_median"], f"Median: {float(s['terminal_median']):,.0f}", _C[0], "solid"),
        (s["terminal_p95"], f"95th pct: {float(s['terminal_p95']):,.0f}", _C[2], "dot"),
    ))
    _base_layout(fig, title, "Terminal portfolio value ($)", "Number of paths", legend=True, note=MC_DISCLAIMER)
    fig.update_xaxes(tickformat=",.0f")
    fig.update_layout(hovermode="closest", bargap=0.02)
    return fig


# ---------------------------------------------------------------------------
# Stress tests
# ---------------------------------------------------------------------------
def _stress_note(result: StressTestResult) -> str:
    return result.disclaimer


def stress_market_chart(result: StressTestResult) -> go.Figure:
    """Bar chart of portfolio return under each market shock (stacked by asset contribution)."""
    if not isinstance(result, StressTestResult):
        raise ValueError("result must be a StressTestResult.")
    contrib = result.market_shock_contributions.sort_index(ascending=False)
    x = [f"{s:+.0%} market" for s in contrib.index]
    fig = go.Figure()
    for i, asset in enumerate(contrib.columns):
        if (contrib[asset].abs() < 1e-15).all():
            continue
        fig.add_trace(go.Bar(
            x=x, y=contrib[asset].to_numpy(dtype="float64"), name=str(asset),
            marker=dict(color=_color(i)), hovertemplate="%{y:.1%}",
        ))
    total = result.market_shocks.sort_index(ascending=False)["portfolio_return"]
    fig.add_trace(go.Scatter(
        x=x, y=total.to_numpy(dtype="float64"), mode="markers+text", name="Portfolio",
        marker=dict(color="#1a1a1a", size=9, symbol="diamond"),
        text=[f"{v:.1%}" for v in total], textposition="bottom center",
        hovertemplate="%{y:.1%}",
    ))
    _base_layout(
        fig, f"Market shock: portfolio beta {result.portfolio_beta:.2f}", "Hypothetical market move",
        "Portfolio return", y_format=".0%", note=_stress_note(result) + " Linear beta model, no alpha or idiosyncratic risk.",
    )
    fig.update_layout(barmode="relative")
    return fig


def stress_vol_chart(result: StressTestResult) -> go.Figure:
    """Grouped bars of 1-day VaR and CVaR for each volatility multiplier."""
    if not isinstance(result, StressTestResult):
        raise ValueError("result must be a StressTestResult.")
    t = result.vol_shocks
    x = [f"{k:g}x" for k in t.index]
    conf = f"{result.params.get('confidence', config.VAR_CONFIDENCE):.0%}"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=t["var"].to_numpy(dtype="float64"), name=f"VaR {conf}",
                         marker=dict(color=_C[0]), hovertemplate="%{y:.2%}"))
    fig.add_trace(go.Bar(x=x, y=t["cvar"].to_numpy(dtype="float64"), name=f"CVaR {conf}",
                         marker=dict(color=_C[1]), hovertemplate="%{y:.2%}"))
    _base_layout(fig, "Volatility shock: 1-day loss measures", "Volatility multiplier (1x = baseline)",
                 "Loss as share of portfolio", y_format=".1%", note=_stress_note(result))
    fig.update_layout(barmode="group")
    return fig


def stress_scenarios_chart(result: StressTestResult) -> go.Figure:
    """Grouped bars of historical-scenario returns (constant-weight vs buy-and-hold)."""
    if not isinstance(result, StressTestResult):
        raise ValueError("result must be a StressTestResult.")
    t = result.historical_scenarios
    if t.empty:
        return _empty_figure("Historical scenarios", "No scenario window is covered by the data.")
    x = [f"{n}\n({s:%Y-%m-%d} to {e:%Y-%m-%d})".replace("\n", "<br>") for n, s, e in zip(t.index, t["start"], t["end"])]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=t["constant_weight_return"].to_numpy(dtype="float64"), name="Constant weight",
                         marker=dict(color=_C[0]), hovertemplate="%{y:.1%}"))
    fig.add_trace(go.Bar(x=x, y=t["buy_and_hold_return"].to_numpy(dtype="float64"), name="Buy and hold",
                         marker=dict(color=_C[1]), hovertemplate="%{y:.1%}"))
    _base_layout(fig, "Historical scenario replay on current weights", None, "Return over window", y_format=".0%",
                 height=460, note=_stress_note(result) + " Hindsight windows (market peak to trough).")
    fig.update_layout(barmode="group")
    return fig


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------
def anomaly_chart(returns: pd.Series, result: AnomalyResult) -> go.Figure:
    """Daily returns with flagged days marked, and the anomaly score underneath."""
    if not isinstance(result, AnomalyResult):
        raise ValueError("result must be an AnomalyResult.")
    r = _check_series(returns, "returns", min_length=2)
    missing = result.features.index.difference(r.index)
    if len(missing) > 0:
        raise ValueError("result was computed on dates that are not in returns.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=r.index, y=r.to_numpy(dtype="float64"), mode="lines", name="Daily return",
                             line=dict(color=_C[0], width=1), hovertemplate="%{y:.2%}"), row=1, col=1)
    flagged = result.is_anomaly[result.is_anomaly].index
    fig.add_trace(go.Scatter(
        x=flagged, y=r.loc[flagged].to_numpy(dtype="float64"), mode="markers", name="Flagged day",
        marker=dict(color=_C[7], size=7, line=dict(color="#ffffff", width=1)),
        customdata=result.scores.loc[flagged].to_numpy(dtype="float64"),
        hovertemplate="%{y:.2%} (score %{customdata:.3f})",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=result.scores.index, y=result.scores.to_numpy(dtype="float64"), mode="lines",
                             name="Anomaly score", line=dict(color=_C[6], width=1.2), hovertemplate="%{y:.3f}"),
                  row=2, col=1)
    fit_end = result.params.get("fit_end")
    scope = "in-sample fit" if fit_end is None else f"fitted up to {pd.Timestamp(fit_end):%Y-%m-%d}"
    _base_layout(fig, "Unusual days flagged by Isolation Forest", None, None, height=520,
                 note=f"{result.disclaimer} ({scope}; about {result.params['contamination']:.0%} flagged by construction.)")
    fig.update_yaxes(title_text="Daily return", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Anomaly score", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    return fig
