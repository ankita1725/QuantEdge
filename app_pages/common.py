"""Shared state, data loading and persistence helpers for the Streamlit pages."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
import sqlite3
from typing import Any, Callable

import pandas as pd
import streamlit as st

import config
from core.data_loader import MarketData, fetch_yfinance, load_csv, load_sample
from core.preprocessing import CleaningSummary, clean_prices
from database.db import Database, resolve_db_path

SAMPLE_CAVEAT: str = (
    "Sample data: AAPL, MSFT, GOOGL, NVDA and SPY were chosen with hindsight and rose strongly over "
    "2020-2025. Results on this sample look better than a portfolio chosen in advance would."
)
SOURCES: tuple[str, str, str] = ("Bundled sample (offline)", "Upload CSV", "Download from Yahoo Finance")
MAX_SELECTED_ASSETS: int = 20


@dataclass(frozen=True)
class Context:
    """Everything a page needs: cleaned prices and the validated portfolio inputs."""

    prices: pd.DataFrame
    assets: list[str]
    weights: dict[str, float]
    mode: str
    capital: float
    rf: float
    source: str
    is_sample: bool
    cleaning: CleaningSummary
    portfolio_name: str

    @property
    def signature(self) -> tuple:
        """Changes whenever any input that affects results changes."""
        return (
            self.source, tuple(self.prices.columns), len(self.prices), str(self.prices.index[0]),
            str(self.prices.index[-1]), tuple(sorted(self.weights.items())), self.mode, self.capital, self.rf,
        )


# ---------------------------------------------------------------------------
# Results kept between reruns
# ---------------------------------------------------------------------------
def get_result(key: str, signature: tuple) -> Any | None:
    """Return the stored result for ``key`` only if it was computed for exactly ``signature``."""
    entry = st.session_state.get(f"result::{key}")
    return entry["value"] if entry and entry["signature"] == signature else None


def set_result(key: str, signature: tuple, value: Any) -> None:
    st.session_state[f"result::{key}"] = {"signature": signature, "value": value}


def stale_notice(key: str, signature: tuple) -> None:
    """Tell the person when the displayed result no longer matches the inputs (it is then hidden)."""
    entry = st.session_state.get(f"result::{key}")
    if entry and entry["signature"] != signature:
        st.info("The inputs changed since the last run, so the old result is hidden. Run again to update it.")


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _sample_market() -> MarketData:
    return load_sample()


@st.cache_data(show_spinner=False)
def _csv_market(data: bytes, name: str) -> MarketData:
    buf = io.BytesIO(data)
    buf.name = name
    return load_csv(buf)


@st.cache_data(show_spinner=False)
def _clean(prices: pd.DataFrame) -> tuple[pd.DataFrame, CleaningSummary]:
    return clean_prices(prices)


def _load_market() -> tuple[MarketData | None, str]:
    """Draw the data-source controls and return ``(market_data, source_label)``."""
    source = st.sidebar.radio("Data source", SOURCES, key="data_source")
    if source == SOURCES[0]:
        return _sample_market(), "Bundled sample"
    if source == SOURCES[1]:
        up = st.sidebar.file_uploader(
            "Price CSV", type=["csv"], help="Wide (Date plus one column per ticker) or long (Date, Symbol, Close).",
        )
        if up is None:
            st.sidebar.caption("Upload a CSV to continue.")
            return None, ""
        try:
            return _csv_market(up.getvalue(), up.name), f"Upload: {up.name} ({up.size} bytes)"
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            st.sidebar.error(f"This file could not be read as a price table: {exc}")
            return None, ""
    tickers = st.sidebar.text_input("Tickers (comma separated)", "AAPL, MSFT, GOOGL, NVDA, SPY", key="yf_tickers")
    c1, c2 = st.sidebar.columns(2)
    start = c1.date_input("Start", pd.Timestamp(config.DEFAULT_START), key="yf_start")
    end = c2.date_input("End", pd.Timestamp(config.DEFAULT_END), key="yf_end")
    if st.sidebar.button("Download prices", key="yf_go"):
        names = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        try:
            with st.spinner("Downloading..."):
                md = fetch_yfinance(names, str(start), str(end))
            st.session_state["yf_market"] = (md, f"Yahoo Finance: {', '.join(names)} {start} to {end}")
        except Exception as exc:  # noqa: BLE001 - network/library errors vary; shown to the person
            st.sidebar.error(f"The download did not work ({exc}). Check the tickers and your connection, "
                             "or use the bundled sample or a CSV upload instead.")
            st.session_state.pop("yf_market", None)
    stored = st.session_state.get("yf_market")
    if stored is None:
        st.sidebar.caption("Press Download prices to load data.")
        return None, ""
    return stored[0], stored[1]


# ---------------------------------------------------------------------------
# Sidebar: build the Context
# ---------------------------------------------------------------------------
def build_context() -> Context | None:
    """Draw the data and portfolio controls in the sidebar; ``None`` until the inputs are usable."""
    market, source = _load_market()
    if market is None:
        return None
    try:
        clean, summary = _clean(market.prices)
    except ValueError as exc:
        st.sidebar.error(f"The prices could not be cleaned: {exc}")
        return None

    st.sidebar.divider()
    columns = list(clean.columns)
    assets = st.sidebar.multiselect(
        "Assets in the portfolio", columns, default=columns, max_selections=MAX_SELECTED_ASSETS, key=f"assets_{source}",
    )
    if not assets:
        st.sidebar.warning("Choose at least one asset.")
        return None

    weighting = st.sidebar.radio("Weights", ("Equal weight", "Custom (%)"), key="weighting")
    if weighting == "Equal weight":
        weights = {a: 1.0 / len(assets) for a in assets}
    else:
        n = len(assets)
        pct = {a: st.sidebar.number_input(f"{a} (%)", 0.0, 100.0, round(100.0 / n, 2), step=0.5, format="%.2f",
                                          key=f"w_{source}_{a}") for a in assets}
        total = sum(pct.values())
        if abs(total - 100.0) > 1e-6:
            st.sidebar.error(f"Weights add up to {total:.2f}%, not 100%. Adjust them so they total exactly 100%.")
            return None
        weights = {a: v / 100.0 for a, v in pct.items()}

    mode = st.sidebar.radio(
        "Portfolio mode", ("constant_weight", "buy_and_hold"), format_func=lambda m: m.replace("_", " ").capitalize(),
        help="Constant weight restores the target weights every day. Buy and hold never rebalances.", key="mode",
    )
    capital = st.sidebar.number_input("Starting capital ($)", 100.0, 1e9, 10_000.0, step=1_000.0, key="capital")
    rf = st.sidebar.number_input("Risk-free rate (% per year)", 0.0, 25.0, config.RISK_FREE_RATE_ANNUAL * 100, step=0.25,
                                 key="rf") / 100.0
    name = st.sidebar.text_input("Portfolio name (for saving)", "My portfolio", key="portfolio_name").strip()
    return Context(clean, assets, weights, mode, float(capital), float(rf), source,
                   source == "Bundled sample", summary, name)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_database(path: str) -> Database:
    return Database(path)


PUBLIC_HOST_SUFFIXES: tuple[str, ...] = (".streamlit.app",)
_SESSION_DB_KEY = "_session_database"


def _request_host() -> str:
    """Host name the browser used to reach this app ('' when unknown, e.g. in tests)."""
    try:
        return str(st.context.headers.get("Host", "") or "")
    except Exception:  # no request context (bare mode, tests)
        return ""


def host_is_public(host: str) -> bool:
    """True for a shared public host such as Streamlit Community Cloud."""
    h = host.lower().split(":")[0]
    return any(h.endswith(suffix) for suffix in PUBLIC_HOST_SUFFIXES)


def is_hosted() -> bool:
    """True when many strangers share this server.

    An explicit ``QUANTEDGE_DB_PATH`` always means "use that file", so it turns this off.
    """
    return not os.environ.get("QUANTEDGE_DB_PATH") and host_is_public(_request_host())


def storage_description() -> str:
    """Where saved results live, in words for the person using the page."""
    if is_hosted():
        return ("this browser session only. This is a public demo, so nobody else can see your saved results, "
                "and they disappear when you close the tab or the app restarts")
    return resolve_db_path(None)


def database() -> Database:
    """The database for this visitor: private and in memory on a public host, the shared file otherwise."""
    if is_hosted():
        if _SESSION_DB_KEY not in st.session_state:
            st.session_state[_SESSION_DB_KEY] = Database(":memory:")
        return st.session_state[_SESSION_DB_KEY]
    return get_database(resolve_db_path(None))


def _same_portfolio(saved: dict[str, Any], ctx: Context) -> bool:
    w = saved["weights"]
    return (
        saved["mode"] == ctx.mode
        and abs(float(saved["initial_capital"]) - ctx.capital) < 1e-9
        and set(w) == set(ctx.weights)
        and all(abs(float(w[a]) - ctx.weights[a]) < 1e-12 for a in ctx.weights)
    )


def ensure_portfolio(db: Database, ctx: Context) -> int:
    """Id of the saved portfolio matching the current inputs, creating it if the name is new.

    A name that exists with *different* weights, mode or capital is refused: overwriting would leave
    earlier runs attached to a portfolio they were not computed for.
    """
    existing = db.get_portfolio_by_name(ctx.portfolio_name) if ctx.portfolio_name else None
    if existing is not None:
        if _same_portfolio(existing, ctx):
            return int(existing["id"])
        raise ValueError(
            f"A saved portfolio named '{ctx.portfolio_name}' already has different weights, mode or capital. "
            "Choose another portfolio name in the sidebar."
        )
    return db.save_portfolio(ctx.portfolio_name, ctx.weights, ctx.mode, ctx.capital)


def save_controls(ctx: Context, key: str, saver: Callable[[Database, int, str], int]) -> None:
    """An expander with a Save button; ``saver(db, portfolio_id, label)`` stores the current result."""
    with st.expander("Save this result"):
        st.caption(f"Saved under the portfolio '{ctx.portfolio_name or '(name missing)'}' in {storage_description()}.")
        label = st.text_input("Label (optional)", key=f"{key}_label", max_chars=config_label_max())
        if st.button("Save to database", key=f"{key}_save"):
            try:
                db = database()
                run_id = saver(db, ensure_portfolio(db, ctx), label.strip())
                st.success(f"Saved as run #{run_id}. Find it under Saved results.")
            except (ValueError, TypeError, sqlite3.Error, OSError) as exc:
                st.error(f"Could not save: {exc}")


def config_label_max() -> int:
    from database.db import MAX_LABEL_LENGTH

    return MAX_LABEL_LENGTH
