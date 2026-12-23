"""Monte Carlo page."""

from __future__ import annotations

import streamlit as st

import config
from app_pages.common import Context, get_result, save_controls, set_result, stale_notice
from portfolio.portfolio_manager import compute_portfolio
from simulation.monte_carlo import run_monte_carlo
from visualization import charts, dashboard as D


def render(ctx: Context) -> None:
    st.header("Monte Carlo simulation")
    st.caption("Simulates many possible futures from the portfolio's own historical daily returns. "
               "These are model-based scenarios, not predictions.")
    c1, c2, c3, c4 = st.columns(4)
    n = c1.number_input("Simulations", 100, config.MAX_SIMULATIONS, 5_000, step=500, key="mc_n")
    horizon = c2.number_input("Horizon (trading days)", 5, config.MAX_HORIZON_DAYS, config.TRADING_DAYS, step=21, key="mc_h")
    seed = c3.number_input("Random seed", 0, 2**31 - 1, 42, step=1, key="mc_seed",
                           help="The same seed gives the same result.")
    mode = c4.selectbox("Method", ("gbm", "bootstrap"), key="mc_mode",
                        help="gbm: normal log returns with the sample mean and volatility. bootstrap: resamples historical days.")

    sig = ctx.signature + (int(n), int(horizon), int(seed), mode)
    if st.button("Run simulation", key="mc_run"):
        try:
            with st.spinner("Simulating..."):
                pr = compute_portfolio(ctx.prices, ctx.weights, ctx.mode, ctx.capital)
                set_result("mc", sig, run_monte_carlo(pr.portfolio_returns, ctx.capital, int(n), int(horizon), int(seed), mode))
        except ValueError as exc:
            st.error(f"The simulation could not run: {exc}")
    result = get_result("mc", sig)
    if result is None:
        stale_notice("mc", sig)
        st.info("Choose the settings and press Run simulation.")
        return

    D.render_metric_cards(D.monte_carlo_metric_cards(result))
    D.render_warnings(result.warnings)
    D.render_figure(charts.monte_carlo_fan_chart(result))
    D.render_figure(charts.monte_carlo_terminal_chart(result))
    D.render_disclaimer(result.disclaimer)
    save_controls(ctx, "mc", lambda db, pid, lab: db.save_monte_carlo(result, pid, lab))
