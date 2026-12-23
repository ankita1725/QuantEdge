"""Strategy comparison page."""

from __future__ import annotations

import streamlit as st

import config
from app_pages.common import Context, get_result, set_result, stale_notice
from strategies.comparison import compare_strategies, presets
from visualization import charts, dashboard as D


def render(ctx: Context) -> None:
    st.header("Strategy comparison")
    st.caption("Runs fixed moving-average settings on the same data, weights and costs, next to buy and hold. "
               "Nothing is optimised, ranked or marked as best. The settings are conventional pairs chosen in advance.")
    names = st.multiselect("Strategies to compare", list(config.COMPARISON_PRESETS), default=list(config.COMPARISON_PRESETS),
                           key="cmp_names")
    cost = st.number_input("One-way cost (bps)", 0.0, 500.0, config.TRANSACTION_COST_BPS, step=1.0, key="cmp_cost")

    sig = ctx.signature + (tuple(names), float(cost))
    if st.button("Compare", key="cmp_run"):
        if not names:
            st.error("Choose at least one strategy.")
        else:
            try:
                with st.spinner("Running..."):
                    set_result("comparison", sig, compare_strategies(
                        ctx.prices, ctx.weights, presets(names), float(cost), ctx.capital, ctx.rf))
            except ValueError as exc:
                st.error(f"The comparison could not run: {exc}")
    result = get_result("comparison", sig)
    if result is None:
        stale_notice("comparison", sig)
        st.info("Choose the strategies and press Compare.")
        return

    D.render_table(D.comparison_display_table(result))
    D.render_warnings(result.warnings)
    D.render_figure(charts.equity_curve_chart({c: result.equity[c] for c in result.equity.columns},
                                              title="Strategies and buy and hold", log_y=st.checkbox("Log scale", key="cmp_log")))
    D.render_disclaimer(result.disclaimer)
