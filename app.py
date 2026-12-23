"""QuantEdge Streamlit application.

Run with ``streamlit run app.py``. This file only draws the sidebar and routes to the pages in
``app_pages``; all calculations live in the engine packages.
"""

from __future__ import annotations

import streamlit as st

from app_pages import backtest, comparison, intro, monte_carlo, overview, risk, saved, stress_anomaly
from app_pages.common import build_context
from visualization.dashboard import GENERAL_DISCLAIMER, render_disclaimer

st.set_page_config(page_title="QuantEdge: portfolio risk and strategy lab", layout="wide")

PAGES = {
    "Introduction": None,  # needs no market data
    "Overview": overview.render,
    "Portfolio and risk": risk.render,
    "Backtest": backtest.render,
    "Strategy comparison": comparison.render,
    "Monte Carlo": monte_carlo.render,
    "Stress and anomalies": stress_anomaly.render,
    "Saved results": None,  # needs no market data
}


def main() -> None:
    st.sidebar.title("QuantEdge")
    st.sidebar.caption("Portfolio risk and strategy lab")
    page = st.sidebar.radio("Section", list(PAGES), key="section")
    st.sidebar.divider()
    ctx = build_context()

    if PAGES[page] is None:
        (intro if page == "Introduction" else saved).render()
    elif ctx is None:
        st.title("QuantEdge")
        st.info("Load price data and set the portfolio in the sidebar to begin.")
    else:
        try:
            PAGES[page](ctx)
        except ValueError as exc:  # engine input validation: show it, keep the app usable
            st.error(f"This analysis could not run: {exc}")
    st.divider()
    render_disclaimer(GENERAL_DISCLAIMER)


main()
