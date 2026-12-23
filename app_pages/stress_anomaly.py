"""Stress tests and anomaly detection page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from app_pages.common import Context, get_result, save_controls, set_result, stale_notice
from ml.anomaly_detection import detect_anomalies
from portfolio.portfolio_manager import compute_portfolio
from risk.stress_testing import run_stress_tests_from_prices
from visualization import charts, dashboard as D


def _stress(ctx: Context) -> None:
    st.caption("Hypothetical what-if scenarios applied to today's weights. They are not predictions.")
    cols = list(ctx.prices.columns)
    default = cols.index(config.STRESS_MARKET_TICKER) if config.STRESS_MARKET_TICKER in cols else 0
    market = st.selectbox("Market series (used for betas)", cols, index=default, key="st_market",
                          help="It does not need to be in the portfolio.")
    sig = ctx.signature + (market,)
    if st.button("Run stress tests", key="st_run"):
        try:
            with st.spinner("Running..."):
                set_result("stress", sig, run_stress_tests_from_prices(ctx.prices, ctx.weights, market))
        except ValueError as exc:
            st.error(f"The stress tests could not run: {exc}")
    result = get_result("stress", sig)
    if result is None:
        stale_notice("stress", sig)
        st.info("Press Run stress tests.")
        return
    tables = D.stress_display_tables(result)
    D.render_metric_cards([D.MetricCard("Portfolio beta", D.format_ratio(result.portfolio_beta),
                                        f"Sensitivity to {market}: a 1% market move maps to about this many percent.")], columns=1)
    D.render_warnings(result.warnings)
    st.subheader("Market shocks")
    D.render_figure(charts.stress_market_chart(result))
    D.render_table(tables["market"])
    st.subheader("Volatility shocks")
    D.render_figure(charts.stress_vol_chart(result))
    D.render_table(tables["volatility"])
    st.subheader("Historical scenarios")
    D.render_figure(charts.stress_scenarios_chart(result))
    D.render_table(tables["historical"])
    with st.expander("Betas and worst windows"):
        D.render_table(tables["betas"])
        D.render_table(tables["worst"])
    D.render_disclaimer(result.disclaimer)
    save_controls(ctx, "stress", lambda db, pid, lab: db.save_stress_test(result, pid, lab))


def _anomaly(ctx: Context) -> None:
    st.caption("Flags days that look statistically unusual compared with the recent past. "
               "The share of flagged days is set by the contamination setting, not discovered.")
    pr = compute_portfolio(ctx.prices, ctx.weights, ctx.mode, ctx.capital)
    returns = pr.portfolio_returns
    c1, c2, c3 = st.columns(3)
    window = c1.number_input("Trailing window (days)", 5, 252, config.ANOMALY_WINDOW, step=1, key="an_window")
    contamination = c2.number_input("Share of days to flag", 0.001, 0.2, config.ANOMALY_CONTAMINATION, step=0.005,
                                    format="%.3f", key="an_cont")
    fit = c3.radio("Model fitted on", ("All days (in-sample)", "Days up to a date (out-of-sample after)"), key="an_fit")
    fit_end = None
    if fit.startswith("Days"):
        mid = returns.index[len(returns) // 2]
        fit_end = pd.Timestamp(st.date_input("Fit up to", mid.date(), min_value=returns.index[0].date(),
                                             max_value=returns.index[-1].date(), key="an_fit_end"))
    sig = ctx.signature + (int(window), float(contamination), None if fit_end is None else str(fit_end))
    if st.button("Run anomaly detection", key="an_run"):
        try:
            with st.spinner("Running..."):
                set_result("anomaly", sig, detect_anomalies(returns, int(window), float(contamination), fit_end=fit_end))
        except ValueError as exc:
            st.error(f"Anomaly detection could not run: {exc}")
    result = get_result("anomaly", sig)
    if result is None:
        stale_notice("anomaly", sig)
        st.info("Press Run anomaly detection.")
        return
    D.render_metric_cards([
        D.MetricCard("Days analysed", f"{len(result.scores):,}"),
        D.MetricCard("Days flagged", f"{int(result.is_anomaly.sum()):,}"),
    ], columns=2)
    D.render_warnings(result.warnings)
    D.render_figure(charts.anomaly_chart(returns, result))
    st.subheader("Highest-scoring flagged days")
    D.render_table(D.anomaly_display_table(result, top=20))
    D.render_disclaimer(result.disclaimer)
    save_controls(ctx, "anomaly", lambda db, pid, lab: db.save_anomaly(result, pid, lab))


def render(ctx: Context) -> None:
    st.header("Stress tests and anomaly detection")
    t1, t2 = st.tabs(["Stress tests", "Anomaly detection"])
    with t1:
        _stress(ctx)
    with t2:
        _anomaly(ctx)
