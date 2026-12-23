"""Portfolio and risk page."""

from __future__ import annotations

import streamlit as st

from app_pages.common import Context, save_controls
from portfolio.portfolio_manager import compute_portfolio
from risk.risk_report import build_risk_report
from visualization import charts, dashboard as D


def render(ctx: Context) -> None:
    st.header("Portfolio and risk")
    chosen = compute_portfolio(ctx.prices, ctx.weights, ctx.mode, ctx.capital)
    other_mode = "buy_and_hold" if ctx.mode == "constant_weight" else "constant_weight"
    other = compute_portfolio(ctx.prices, ctx.weights, other_mode, ctx.capital)
    report = build_risk_report(chosen, rf_annual=ctx.rf)

    st.caption(f"Mode: {ctx.mode.replace('_', ' ')}. Risk-free rate {ctx.rf:.2%}. Simple daily returns, 252 trading days a year.")
    D.render_metric_cards(D.risk_metric_cards(report))
    D.render_warnings(report.warnings)

    label = {"constant_weight": "Constant weight", "buy_and_hold": "Buy and hold"}
    D.render_figure(charts.equity_curve_chart({label[ctx.mode]: chosen.equity_curve, label[other_mode]: other.equity_curve},
                                              title="Portfolio value"))
    D.render_figure(charts.drawdown_chart(chosen.equity_curve))
    left, right = st.columns(2)
    with left:
        D.render_figure(charts.rolling_volatility_chart(chosen.portfolio_returns))
    with right:
        D.render_figure(charts.return_distribution_chart(chosen.portfolio_returns, report.var_95, report.cvar_95, report.confidence))
    D.render_disclaimer(D.GENERAL_DISCLAIMER)
    save_controls(ctx, "risk", lambda db, pid, lab: db.save_risk_report(report, pid, lab))
