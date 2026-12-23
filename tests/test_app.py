"""Headless tests of the Streamlit app (Streamlit's AppTest): every page, key interactions and persistence.

Displayed numbers are compared with the engine's own results, so these tests fail if a page wires
inputs to the engine incorrectly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from database.db import Database
from portfolio.portfolio_manager import compute_portfolio
from risk.risk_report import build_risk_report
from strategies.backtester import run_backtest
from strategies.moving_average import MovingAverageCrossover
from visualization import dashboard as D

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Introduction", "Overview", "Portfolio and risk", "Backtest", "Strategy comparison", "Monte Carlo", "Stress and anomalies", "Saved results"]


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    return clean_prices(load_sample().prices)[0]


@pytest.fixture()
def db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "app_test.db"
    monkeypatch.setenv("QUANTEDGE_DB_PATH", str(path))
    return path


@pytest.fixture()
def at(db_path) -> AppTest:
    return AppTest.from_file(APP, default_timeout=90).run()


def go(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="section").set_value(page).run()
    return at


def ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [e.value for e in at.error]
    parts += [i.value for i in at.info] + [w.value for w in at.warning] + [s.value for s in at.success]
    return "\n".join(parts)


EQUAL = {a: 0.2 for a in ["AAPL", "MSFT", "GOOGL", "NVDA", "SPY"]}


# ---------------------------------------------------------------------------
def test_every_page_renders_without_errors_on_defaults(at) -> None:
    ok(at)
    for page in PAGES:
        go(at, page)
        ok(at)
        assert not at.error, (page, [e.value for e in at.error])
    assert any("educational and research tool" in c.value for c in at.caption)  # disclaimer on every page


def test_overview_shows_sample_caveat_and_correct_counts(at, clean) -> None:
    go(at, "Overview")
    m = metrics(at)
    assert m["Assets in portfolio"] == "5" and m["Trading days"] == f"{len(clean):,}"
    assert m["Data starts"] == D.format_month_year(clean.index[0]) and m["Data ends"] == D.format_month_year(clean.index[-1])
    assert any("hindsight" in w.value for w in at.warning)
    corr_metrics = [k for k in m if "correlation" in k.lower() or "Diversification" in k]
    assert len(corr_metrics) == 2


def test_risk_page_matches_engine(at, clean) -> None:
    go(at, "Portfolio and risk")
    rep = build_risk_report(compute_portfolio(clean, EQUAL), rf_annual=0.0)
    m = metrics(at)
    assert m["Sharpe"] == D.format_ratio(rep.sharpe)
    assert m["Max drawdown"] == D.format_percent(rep.max_drawdown)
    assert m["VaR 95% (1 day)"] == D.format_percent(rep.var_95, 2)
    assert m["CAGR"] == D.format_percent(rep.cagr, signed=True)


def test_sidebar_inputs_change_the_results(at, clean) -> None:
    at.sidebar.number_input(key="rf").set_value(4.0)
    at.sidebar.radio(key="mode").set_value("buy_and_hold")
    at.sidebar.number_input(key="capital").set_value(50_000.0).run()
    go(at, "Portfolio and risk")
    rep = build_risk_report(compute_portfolio(clean, EQUAL, "buy_and_hold", 50_000.0), rf_annual=0.04)
    assert metrics(at)["Sharpe"] == D.format_ratio(rep.sharpe)
    assert metrics(at)["Total return"] == D.format_percent(rep.total_return, signed=True)


def test_custom_weights_must_total_100_and_are_never_renormalised(at, clean) -> None:
    go(at, "Overview")
    at.sidebar.radio(key="weighting").set_value("Custom (%)").run()
    ok(at)
    assert not at.sidebar.error  # 5 x 20.00 = 100
    at.sidebar.number_input(key="w_Bundled sample_AAPL").set_value(30.0).run()
    assert any("not 100%" in e.value for e in at.sidebar.error)
    assert any("Load price data" in i.value for i in at.info)  # the analysis is blocked, not silently fixed
    for a, v in {"AAPL": 40.0, "MSFT": 30.0, "GOOGL": 20.0, "NVDA": 10.0, "SPY": 0.0}.items():
        at.sidebar.number_input(key=f"w_Bundled sample_{a}").set_value(v)
    at.run()
    assert not at.sidebar.error
    go(at, "Portfolio and risk")
    w = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}
    assert metrics(at)["Sharpe"] == D.format_ratio(build_risk_report(compute_portfolio(clean, w)).sharpe)


def test_backtest_page_matches_engine_and_validates(at, clean) -> None:
    go(at, "Backtest")
    assert any("Press Run backtest" in i.value or "press Run backtest" in i.value for i in at.info)
    at.button(key="bt_run").click().run()
    ok(at)
    solo = run_backtest(clean, EQUAL, MovingAverageCrossover(20, 50, 1), config.TRANSACTION_COST_BPS, 10_000.0, 0.0)
    labels = [m.label for m in at.metric]
    assert "Closed trades" in labels
    values = metrics(at)
    assert values["Closed trades"] == str(int(solo.metrics["n_trades"]))
    assert D.format_money(solo.strategy_equity.iloc[-1]) in [m.value for m in at.metric]
    assert D.format_money(solo.benchmark_equity.iloc[-1]) in [m.value for m in at.metric]
    # invalid windows: error shown, no crash
    at.number_input(key="bt_short").set_value(60).run()
    at.button(key="bt_run").click().run()
    ok(at)
    assert any("smaller than the long window" in e.value for e in at.error)


def test_results_are_hidden_when_inputs_change(at) -> None:
    go(at, "Backtest")
    at.button(key="bt_run").click().run()
    assert any(m.label == "Closed trades" for m in at.metric)
    at.number_input(key="bt_cost").set_value(25.0).run()
    assert not any(m.label == "Closed trades" for m in at.metric)
    assert any("inputs changed" in i.value for i in at.info)


def test_comparison_page(at, clean) -> None:
    go(at, "Strategy comparison")
    at.button(key="cmp_run").click().run()
    ok(at)
    assert at.dataframe, "comparison table missing"
    df = at.dataframe[0].value
    assert list(df["Strategy"]) == list(config.COMPARISON_PRESETS) + [config.BENCHMARK_LABEL]
    solo = run_backtest(clean, EQUAL, MovingAverageCrossover(50, 200, 2), config.TRANSACTION_COST_BPS, 10_000.0, 0.0)
    row = df[df["Strategy"] == "SMA 50/200, lag 2"].iloc[0]
    assert row["Sharpe"] == D.format_ratio(solo.strategy_report.sharpe)
    assert any("selection bias" in m.value for m in at.markdown)
    assert any("not ranked" in c.value for c in at.caption)
    at.multiselect(key="cmp_names").set_value([]).run()
    at.button(key="cmp_run").click().run()
    assert any("at least one strategy" in e.value for e in at.error)


def test_monte_carlo_page_is_reproducible_and_reports_errors(at, clean) -> None:
    go(at, "Monte Carlo")
    at.number_input(key="mc_n").set_value(300)
    at.number_input(key="mc_h").set_value(63).run()
    at.button(key="mc_run").click().run()
    ok(at)
    from simulation.monte_carlo import run_monte_carlo
    pr = compute_portfolio(clean, EQUAL)
    ref = run_monte_carlo(pr.portfolio_returns, 10_000.0, 300, 63, 42, "gbm")
    assert metrics(at)["Median end value"] == D.format_money(ref.summary["terminal_median"])
    assert any("not predictions" in c.value for c in at.caption)
    # too large a request is refused by the engine and shown as an error, not a crash
    at.number_input(key="mc_n").set_value(config.MAX_SIMULATIONS)
    at.number_input(key="mc_h").set_value(config.MAX_HORIZON_DAYS).run()
    at.button(key="mc_run").click().run()
    ok(at)
    assert any("could not run" in e.value for e in at.error)


def test_stress_and_anomaly_pages(at, clean) -> None:
    go(at, "Stress and anomalies")
    at.button(key="st_run").click().run()
    ok(at)
    from risk.stress_testing import run_stress_tests_from_prices
    ref = run_stress_tests_from_prices(clean, EQUAL)
    assert metrics(at)["Portfolio beta"] == D.format_ratio(ref.portfolio_beta)
    assert any("not predictions" in c.value for c in at.caption)
    at.button(key="an_run").click().run()
    ok(at)
    assert metrics(at)["Days flagged"] == "30"  # 2% of 1,479 feature rows, fixed by construction
    # out-of-sample fit is selectable
    at.radio(key="an_fit").set_value("Days up to a date (out-of-sample after)").run()
    at.button(key="an_run").click().run()
    ok(at)
    rets = compute_portfolio(clean, EQUAL).portfolio_returns
    stored = at.session_state["result::anomaly"]["value"]
    assert stored.params["fit_end"] is not None  # the date chosen in the page reached the engine
    assert pd.Timestamp(stored.params["fit_end"]) == rets.index[len(rets) // 2]  # default: midpoint of the return dates


def test_save_load_delete_round_trip(at, db_path, clean) -> None:
    go(at, "Portfolio and risk")
    at.text_input(key="risk_label").set_value("core risk")
    at.button(key="risk_save").click().run()
    ok(at)
    assert any("Saved as run #1" in s.value for s in at.success)
    with Database(db_path) as db:
        run = db.get_run(1)
        assert run["kind"] == "risk" and run["label"] == "core risk"
        assert db.get_portfolio_by_name("My portfolio")["weights"] == pytest.approx(EQUAL)
        assert run["results"]["sharpe"] == build_risk_report(compute_portfolio(clean, EQUAL)).sharpe
    # same name and same settings: reused, a second run is added to the one portfolio
    at.button(key="risk_save").click().run()
    with Database(db_path) as db:
        assert len(db.list_portfolios()) == 1 and len(db.list_runs()) == 2

    go(at, "Saved results")
    ok(at)
    assert at.selectbox(key="saved_run_id").options == ["2", "1"]  # newest first
    at.selectbox(key="saved_run_id").set_value(1).run()
    ok(at)
    assert any("core risk" in m.value for m in at.markdown)
    # deleting needs the confirmation box
    assert at.button(key="del_1").disabled is True
    at.checkbox(key="del_ok_1").check().run()
    assert at.button(key="del_1").disabled is False
    at.button(key="del_1").click().run()
    with Database(db_path) as db:
        assert db.get_run(1) is None and db.get_run(2) is not None


def test_saving_under_a_name_with_different_settings_is_refused(at, db_path) -> None:
    go(at, "Portfolio and risk")
    at.button(key="risk_save").click().run()
    at.sidebar.radio(key="mode").set_value("buy_and_hold").run()
    go(at, "Portfolio and risk")
    at.button(key="risk_save").click().run()
    assert any("different weights, mode or capital" in e.value for e in at.error)
    with Database(db_path) as db:
        assert len(db.list_runs()) == 1 and db.get_portfolio_by_name("My portfolio")["mode"] == "constant_weight"
    at.sidebar.text_input(key="portfolio_name").set_value("Second").run()
    at.button(key="risk_save").click().run()
    assert any("Saved as run #2" in s.value for s in at.success)
    with Database(db_path) as db:
        assert {p["name"] for p in db.list_portfolios()} == {"My portfolio", "Second"}


def test_save_without_a_portfolio_name_shows_an_error_not_a_crash(at) -> None:
    at.sidebar.text_input(key="portfolio_name").set_value("   ").run()
    go(at, "Portfolio and risk")
    at.button(key="risk_save").click().run()
    ok(at)
    assert any("Could not save" in e.value for e in at.error)


def test_saved_page_works_without_market_data_and_when_empty(db_path) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio(key="data_source").set_value("Upload CSV").run()
    ok(at)
    assert any("Upload a CSV" in c.value for c in at.sidebar.caption)
    go(at, "Overview")
    assert any("Load price data" in i.value for i in at.info)
    go(at, "Introduction")
    ok(at)
    assert not at.info and at.title[0].value == "QuantEdge"  # the introduction needs no data
    go(at, "Saved results")
    ok(at)
    assert any("Nothing saved yet" in i.value for i in at.info)


def test_yahoo_download_errors_are_shown_and_success_loads_data(db_path, monkeypatch) -> None:
    import app_pages.common as common

    def boom(*_a, **_k):
        raise RuntimeError("no network")

    monkeypatch.setattr(common, "fetch_yfinance", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio(key="data_source").set_value("Download from Yahoo Finance").run()
    go(at, "Overview")
    at.sidebar.button(key="yf_go").click().run()
    ok(at)
    assert any("did not work" in e.value for e in at.sidebar.error)
    assert any("Load price data" in i.value for i in at.info)

    monkeypatch.setattr(common, "fetch_yfinance", lambda *a, **k: load_sample())
    at.sidebar.button(key="yf_go").click().run()
    ok(at)
    assert not at.sidebar.error and metrics(at)["Assets in portfolio"] == "5"


def test_engine_validation_errors_are_shown_not_raised(at) -> None:
    # one asset only: correlation is skipped gracefully and the other pages still run
    at.sidebar.multiselect(key="assets_Bundled sample").set_value(["AAPL"]).run()
    go(at, "Overview")
    ok(at)
    assert any("at least two assets" in i.value for i in at.info)
    for page in ("Portfolio and risk", "Backtest", "Strategy comparison", "Monte Carlo", "Stress and anomalies"):
        go(at, page)
        ok(at)


def test_introduction_is_the_first_page_and_explains_every_section(at) -> None:
    from app_pages.intro import SECTIONS

    ok(at)
    assert at.sidebar.radio(key="section").value == "Introduction"
    assert at.title[0].value == "QuantEdge"
    body = " ".join(m.value for m in at.markdown)
    assert all(name in body for name, _, _ in SECTIONS)  # nothing in the app is left unexplained
    assert {name for name, _, _ in SECTIONS} == set(PAGES) - {"Introduction"}
    assert any("hindsight" in m.value for m in at.markdown)  # the sample-data caveat is on the front page
    assert not at.exception and not at.metric  # no analysis runs on the front page


def test_start_button_opens_the_overview(at) -> None:
    at.button(key="intro_start").click().run()
    ok(at)
    assert at.sidebar.radio(key="section").value == "Overview"
    assert metrics(at)["Assets in portfolio"] == "5"


def test_general_disclaimer_is_shown_once_per_page(at) -> None:
    """Regression: the risk page used to repeat the footer disclaimer."""
    for page in ("Overview", "Portfolio and risk"):
        go(at, page)
        n = sum("educational and research tool" in c.value for c in at.caption)
        assert n == 1, (page, n)


# ---------------------------------------------------------------------------
# Public hosting: each visitor gets a private database
# ---------------------------------------------------------------------------
def test_public_host_detection() -> None:
    from app_pages.common import host_is_public

    assert host_is_public("quantedge-abc.streamlit.app")
    assert host_is_public("QuantEdge-ABC.Streamlit.App:443")
    assert not host_is_public("localhost:8501") and not host_is_public("") and not host_is_public("evilstreamlit.app.example.com")


def test_public_host_saves_stay_private_to_the_session(tmp_path, monkeypatch) -> None:
    """On a public host results go to a per-session in-memory DB: no shared file, no cross-visitor leak."""
    monkeypatch.delenv("QUANTEDGE_DB_PATH", raising=False)
    monkeypatch.setattr("config.DEFAULT_DB_PATH", tmp_path / "shared.db")
    monkeypatch.setattr("app_pages.common._request_host", lambda: "quantedge-x.streamlit.app")

    first = AppTest.from_file(APP, default_timeout=90).run()
    go(first, "Portfolio and risk")
    first.button(key="risk_save").click().run()
    ok(first)
    assert any("Saved as run #1" in s.value for s in first.success)
    go(first, "Saved results")
    assert first.selectbox(key="saved_run_id").options == ["1"]
    assert any("this browser session only" in c.value for c in first.caption)

    second = go(AppTest.from_file(APP, default_timeout=90).run(), "Saved results")  # another visitor
    ok(second)
    assert any("Nothing saved yet" in i.value for i in second.info)
    assert not (tmp_path / "shared.db").exists()


def test_explicit_db_path_overrides_public_host_detection(db_path, monkeypatch) -> None:
    monkeypatch.setattr("app_pages.common._request_host", lambda: "quantedge-x.streamlit.app")
    at = AppTest.from_file(APP, default_timeout=90).run()
    go(at, "Portfolio and risk")
    at.button(key="risk_save").click().run()
    with Database(db_path) as db:
        assert len(db.list_runs()) == 1
