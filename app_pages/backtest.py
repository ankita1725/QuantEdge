"""Moving-average backtest page."""

from __future__ import annotations

import streamlit as st

import config
from app_pages.common import Context, get_result, save_controls, set_result, stale_notice
from strategies.backtester import run_backtest
from strategies.moving_average import MovingAverageCrossover
from visualization import charts, dashboard as D


def render(ctx: Context) -> None:
    st.header("Moving-average backtest")
    st.caption("Long or flat, decided per asset by a short average crossing a long average. The weights are restored "
               "daily and the result is compared with buying and holding the same portfolio. "
               "Choose the settings before looking at results: trying many settings and keeping the best overstates performance.")
    c1, c2, c3, c4 = st.columns(4)
    short = c1.number_input("Short SMA (days)", 2, 400, 20, step=1, key="bt_short")
    long = c2.number_input("Long SMA (days)", 3, 1000, 50, step=1, key="bt_long")
    lag = c3.selectbox("Execution lag (days)", (1, 2), key="bt_lag",
                       help="1 trades at the close of the signal day (optimistic). 2 trades one close later (conservative).")
    cost = c4.number_input("One-way cost (bps)", 0.0, 500.0, config.TRANSACTION_COST_BPS, step=1.0, key="bt_cost")

    sig = ctx.signature + (int(short), int(long), int(lag), float(cost))
    if st.button("Run backtest", key="bt_run"):
        if short >= long:
            st.error("The short window must be smaller than the long window.")
        else:
            with st.spinner("Running..."):
                set_result("backtest", sig, run_backtest(
                    ctx.prices, ctx.weights, MovingAverageCrossover(int(short), int(long), int(lag)),
                    float(cost), ctx.capital, ctx.rf))
    result = get_result("backtest", sig)
    if result is None:
        stale_notice("backtest", sig)
        st.info("Choose the settings and press Run backtest.")
        return

    st.caption(result.describe())
    for title, cards in D.backtest_metric_cards(result).items():
        st.subheader(title)
        D.render_metric_cards(cards)
    D.render_warnings(result.warnings)
    D.render_figure(charts.backtest_chart(result, log_y=st.checkbox("Log scale", key="bt_log")))
    with st.expander("Trade log (most recent 100)"):
        D.render_table(D.trades_display_table(result, last=100))
    D.render_disclaimer(D.BACKTEST_DISCLAIMER)
    save_controls(ctx, "backtest", lambda db, pid, lab: db.save_backtest(result, pid, lab))
