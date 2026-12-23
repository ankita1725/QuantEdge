"""Data and portfolio overview page."""

from __future__ import annotations

import streamlit as st

from app_pages.common import SAMPLE_CAVEAT, Context
from core.returns import simple_returns
from portfolio.portfolio_manager import asset_return_summary, correlation_intelligence, correlation_matrix
from visualization import charts, dashboard as D

MAX_CURVES = 8


def render(ctx: Context) -> None:
    st.header("Data and portfolio overview")
    if ctx.is_sample:
        st.warning(SAMPLE_CAVEAT)
    prices = ctx.prices
    D.render_metric_cards([
        D.MetricCard("Assets in portfolio", str(len(ctx.assets))),
        D.MetricCard("Trading days", f"{len(prices):,}"),
        D.MetricCard("Data starts", D.format_month_year(prices.index[0]), help=f"First trading day: {D.format_date(prices.index[0])}"),
        D.MetricCard("Data ends", D.format_month_year(prices.index[-1]), help=f"Last trading day: {D.format_date(prices.index[-1])}"),
    ])
    with st.expander("How the data was cleaned"):
        st.text(ctx.cleaning.summary())
        if ctx.cleaning.note:
            st.caption(ctx.cleaning.note)

    shown = ctx.assets[:MAX_CURVES]
    D.render_figure(charts.equity_curve_chart(
        {a: D.rebased_prices(prices[shown])[a] for a in shown}, title="Prices rebased to 100 at the start",
        log_y=True, value_label="Rebased price (start = 100, log scale)",
    ))
    if len(ctx.assets) > MAX_CURVES:
        st.caption(f"Showing the first {MAX_CURVES} of {len(ctx.assets)} assets.")

    left, right = st.columns(2)
    with left:
        st.subheader("Weights")
        D.render_figure(charts.weights_chart(ctx.weights))
    with right:
        st.subheader("Single-asset history")
        D.render_table(D.asset_summary_display_table(asset_return_summary(prices[ctx.assets])))

    st.subheader("Correlation")
    if len(ctx.assets) < 2:
        st.info("Correlation needs at least two assets.")
    else:
        corr = correlation_matrix(simple_returns(prices[ctx.assets], drop_first=True))
        D.render_figure(charts.correlation_heatmap(corr))
        intel = correlation_intelligence(corr, weights=ctx.weights)
        D.render_metric_cards([
            D.MetricCard("Average pairwise correlation", D.format_ratio(intel.average_pairwise_correlation)),
            D.MetricCard("Diversification ratio", D.format_ratio(intel.diversification_ratio),
                         "Weighted average volatility divided by portfolio volatility; 1.0 means no diversification benefit."),
        ], columns=2)
        if intel.high_correlation_pairs:
            st.caption(f"Pairs with absolute correlation of at least {intel.threshold:.2f}:")
            D.render_table(D.correlation_pairs_display_table(intel.high_correlation_pairs))
