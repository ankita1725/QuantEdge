"""Introduction page: what QuantEdge does and how to use it."""

from __future__ import annotations

import streamlit as st

REPO_URL = "https://github.com/ankita1725/QuantEdge"

SECTIONS: tuple[tuple[str, str, str], ...] = (
    ("Overview", "Look at the data",
     "Price history, the weights you chose, how the assets move together, and how well the portfolio is diversified."),
    ("Portfolio and risk", "Measure the risk",
     "Return, volatility, Sharpe and Sortino ratios, the worst drawdown, and the one-day loss you should expect on a bad day (VaR and CVaR)."),
    ("Backtest", "Test a trading rule",
     "A moving-average rule that is invested or in cash, compared with simply buying and holding. Trading costs and delays are included."),
    ("Strategy comparison", "Compare fixed rules",
     "Several preset moving-average settings side by side. Nothing is optimised and nothing is ranked."),
    ("Monte Carlo", "Simulate the future",
     "Thousands of possible one-year paths built from the portfolio's own history. These are scenarios, not predictions."),
    ("Stress and anomalies", "Break it on purpose",
     "What a market fall, a jump in volatility or a repeat of 2020 or 2022 would do to the portfolio, plus the days that looked unusual."),
    ("Saved results", "Keep your work",
     "Save any result and open it again later."),
)


def _go(section: str) -> None:
    st.session_state["section"] = section


def render() -> None:
    st.title("QuantEdge")
    st.markdown("#### Portfolio risk and strategy lab")
    st.write(
        "QuantEdge takes daily prices for a set of stocks or ETFs, builds a portfolio from the weights you choose, "
        "and answers four questions: **How risky is it? How would a simple trading rule have done? "
        "What could the next year look like? What happens if the market turns bad?**"
    )
    st.button("Start with the sample data", type="primary", on_click=_go, args=("Overview",), key="intro_start")

    st.subheader("How to use it")
    steps = st.columns(3)
    for col, (n, title, text) in zip(steps, (
        ("1", "Choose data", "Use the built-in sample, upload your own price CSV, or download prices from Yahoo Finance. Use the sidebar on the left."),
        ("2", "Set the portfolio", "Pick assets and weights. Weights must add up to exactly 100%; they are never changed behind your back."),
        ("3", "Open a section", "Pick a section in the sidebar. The analysis sections have a Run button, and results appear below it."),
    )):
        with col.container(border=True):
            st.markdown(f"**{n}. {title}**")
            st.caption(text)

    st.subheader("What is inside")
    for start in range(0, len(SECTIONS), 3):
        cols = st.columns(3)
        for col, (name, headline, text) in zip(cols, SECTIONS[start:start + 3]):
            with col.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(f"*{headline}*")
                st.caption(text)

    st.subheader("How to read the results")
    st.markdown(
        "- **No peeking at the future.** A backtest only uses information that was available on each day.\n"
        "- **Costs are included.** Every trade pays a transaction cost, and you can choose how late each trade happens.\n"
        "- **Nothing is tuned.** The tool does not search for the settings that look best, because that makes results look better than they are.\n"
        "- **Scenarios are not forecasts.** Monte Carlo and stress tests show what could happen under stated assumptions.\n"
        "- **The sample data flatters.** The built-in sample (AAPL, MSFT, GOOGL, NVDA, SPY, 2020 to 2025) was picked with hindsight "
        "and rose strongly, so results on it look better than a portfolio chosen in advance would.\n"
        "- **Every method is written down** in the methodology document, including the formulas and their limits."
    )

    st.subheader("Built with")
    st.caption("Python, pandas, NumPy, SciPy, scikit-learn, Plotly, Streamlit and SQLite. All calculations are covered by automated tests. "
               f"Source code: {REPO_URL}")
    st.caption("QuantEdge is an educational and research tool. It is not financial advice.")
