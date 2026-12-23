"""Unit tests for Phase 7 SQLite persistence (database.db).

Covers schema/versioning, portfolio and run CRUD, validation, SQL-injection safety, strict JSON
(NaN/inf), exact pandas round trips with real engine results, rollback on failure,
concurrency, file persistence and path resolution.
"""

from __future__ import annotations

import sqlite3
import threading

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from database import db as dbm
from database.db import Database, from_payload, to_jsonable
from ml.anomaly_detection import detect_anomalies_for_portfolio
from portfolio.portfolio_manager import compute_portfolio
from risk.risk_report import build_risk_report
from risk.stress_testing import run_stress_tests_from_prices
from simulation.monte_carlo import run_monte_carlo
from strategies.backtester import run_backtest
from strategies.moving_average import MovingAverageCrossover

W = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


@pytest.fixture()
def db():
    d = Database(":memory:", now_fn=iter(f"2026-01-01T00:00:{i:02d}.000000Z" for i in range(60)).__next__)
    yield d
    d.close()


@pytest.fixture(scope="module")
def real():
    clean, _ = clean_prices(load_sample().prices)
    pr = compute_portfolio(clean, W)
    return {
        "report": build_risk_report(pr, rf_annual=0.04),
        "bt": run_backtest(clean, W, MovingAverageCrossover(20, 50, 1), 5, rf_annual=0.04),
        "mc": run_monte_carlo(pr.portfolio_returns, 10_000, 300, 252, 42),
        "st": run_stress_tests_from_prices(clean, W),
        "an": detect_anomalies_for_portfolio(pr),
    }


# ---------------------------------------------------------------------------
# Schema and lifecycle
# ---------------------------------------------------------------------------
def test_schema_created_and_versioned(db) -> None:
    assert db.schema_version == config.DB_SCHEMA_VERSION == 1
    tables = {r[0] for r in db._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"portfolios", "analysis_runs"} <= tables
    assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_newer_schema_version_is_refused(tmp_path) -> None:
    path = tmp_path / "future.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA user_version = 99")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError, match="newer"):
        Database(path)


def test_file_database_persists_and_reopens(tmp_path) -> None:
    path = tmp_path / "sub" / "q.db"
    with Database(path) as d:
        pid = d.save_portfolio("Core", W)
        rid = d.save_run("risk", {"x": 1.5}, {"a": 1}, pid, "first")
    with Database(path) as d:
        assert d.schema_version == 1
        assert d.get_portfolio(pid)["name"] == "Core"
        assert d.get_run(rid)["results"] == {"x": 1.5}


def test_path_resolution(monkeypatch, tmp_path) -> None:
    assert dbm.resolve_db_path(":memory:") == ":memory:"
    monkeypatch.setenv("QUANTEDGE_DB_PATH", str(tmp_path / "env.db"))
    assert dbm.resolve_db_path(None) == str(tmp_path / "env.db")
    monkeypatch.delenv("QUANTEDGE_DB_PATH")
    assert dbm.resolve_db_path(None) == str(config.DEFAULT_DB_PATH)
    assert dbm.resolve_db_path("rel/x.db") == str(config.BASE_DIR / "rel" / "x.db")
    assert dbm.resolve_db_path(tmp_path / "abs.db") == str(tmp_path / "abs.db")


# ---------------------------------------------------------------------------
# Portfolios
# ---------------------------------------------------------------------------
def test_portfolio_round_trip_and_listing(db) -> None:
    a = db.save_portfolio("  Growth  ", W, "buy_and_hold", 25_000)
    b = db.save_portfolio("Other", {"AAPL": 0.5, "MSFT": 0.5})
    p = db.get_portfolio(a)
    assert p["name"] == "Growth" and p["mode"] == "buy_and_hold" and p["initial_capital"] == 25_000.0
    assert p["weights"] == W and p["created_at"] == p["updated_at"]
    assert db.get_portfolio_by_name("Other")["id"] == b
    assert [x["id"] for x in db.list_portfolios()] == [a, b]
    assert db.get_portfolio(999) is None and db.get_portfolio_by_name("nope") is None
    assert db.save_portfolio("Pd", pd.Series({"A": 0.25, "B": 0.75})) > b


def test_duplicate_name_and_overwrite_keeps_id_and_runs(db) -> None:
    pid = db.save_portfolio("P", {"A": 1.0})
    rid = db.save_run("risk", {"v": 1}, portfolio_id=pid)
    with pytest.raises(ValueError, match="already exists"):
        db.save_portfolio("P", {"A": 1.0})
    again = db.save_portfolio("P", {"A": 0.5, "B": 0.5}, "buy_and_hold", 5_000, overwrite=True)
    assert again == pid
    p = db.get_portfolio(pid)
    assert p["weights"] == {"A": 0.5, "B": 0.5} and p["mode"] == "buy_and_hold" and p["initial_capital"] == 5_000.0
    assert p["updated_at"] > p["created_at"]
    assert db.get_run(rid) is not None


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"name": ""}, "empty"),
        ({"name": "   "}, "empty"),
        ({"name": "x" * 101}, "longer"),
        ({"name": 5}, "string"),
        ({"weights": {"A": 0.5, "B": 0.6}}, "sum"),
        ({"weights": {"A": -0.1, "B": 1.1}}, "[Nn]egative"),
        ({"weights": {"A": float("nan"), "B": 1.0}}, "finite|NaN"),
        ({"weights": {}}, "empty|non-empty|asset"),
        ({"mode": "rebalance"}, "mode"),
        ({"initial_capital": 0}, "initial_capital"),
        ({"initial_capital": -5}, "initial_capital"),
        ({"initial_capital": float("inf")}, "initial_capital"),
        ({"initial_capital": True}, "initial_capital"),
    ],
)
def test_save_portfolio_validation(db, kwargs, match) -> None:
    args = {"name": "P", "weights": {"A": 0.5, "B": 0.5}}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        db.save_portfolio(**args)
    assert db.list_portfolios() == []


def test_delete_portfolio_cascades_to_runs(db) -> None:
    keep = db.save_portfolio("keep", {"A": 1.0})
    gone = db.save_portfolio("gone", {"A": 1.0})
    r_keep = db.save_run("risk", {"v": 1}, portfolio_id=keep)
    r_gone = db.save_run("risk", {"v": 2}, portfolio_id=gone)
    r_free = db.save_run("risk", {"v": 3})
    assert db.delete_portfolio(gone) is True
    assert db.delete_portfolio(gone) is False
    assert db.get_run(r_gone) is None
    assert db.get_run(r_keep) is not None and db.get_run(r_free) is not None


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
def test_run_crud_filters_order_and_limits(db) -> None:
    p1, p2 = db.save_portfolio("p1", {"A": 1.0}), db.save_portfolio("p2", {"A": 1.0})
    ids = [
        db.save_run("risk", {"n": 1}, portfolio_id=p1, label="a"),
        db.save_run("stress", {"n": 2}, portfolio_id=p1, label="b", disclaimer="D"),
        db.save_run("risk", {"n": 3}, portfolio_id=p2),
        db.save_run("anomaly", {"n": 4}),
    ]
    all_runs = db.list_runs()
    assert [r["id"] for r in all_runs] == ids[::-1]  # newest first
    assert [r["id"] for r in db.list_runs(kind="risk")] == [ids[2], ids[0]]
    assert [r["id"] for r in db.list_runs(portfolio_id=p1)] == [ids[1], ids[0]]
    assert [r["id"] for r in db.list_runs(kind="risk", portfolio_id=p1)] == [ids[0]]
    assert len(db.list_runs(limit=2)) == 2
    assert "results_json" not in all_runs[0] and "results" not in all_runs[0]
    run = db.get_run(ids[1])
    assert run["kind"] == "stress" and run["label"] == "b" and run["disclaimer"] == "D"
    assert run["params"] == {} and run["results"] == {"n": 2} and run["portfolio_id"] == p1
    assert run["created_at"].endswith("Z") and run["created_at"].startswith("2026-01-01T00:00:")
    assert db.delete_run(ids[1]) is True and db.delete_run(ids[1]) is False
    assert db.get_run(ids[1]) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda d: d.save_run("bogus", {}),
        lambda d: d.save_run("risk", {}, portfolio_id=404),
        lambda d: d.save_run("risk", {}, portfolio_id=0),
        lambda d: d.save_run("risk", {}, portfolio_id=True),
        lambda d: d.save_run("risk", {}, label="x" * 201),
        lambda d: d.save_run("risk", {}, label=3),
        lambda d: d.save_run("risk", {}, disclaimer=3),
        lambda d: d.list_runs(kind="bogus"),
        lambda d: d.list_runs(limit=0),
        lambda d: d.list_runs(limit=10_000),
        lambda d: d.list_runs(limit=True),
        lambda d: d.get_run(0),
        lambda d: d.get_run("1"),
        lambda d: d.delete_run(-1),
        lambda d: d.get_portfolio(None),
    ],
)
def test_invalid_arguments_raise_value_error(db, call) -> None:
    with pytest.raises(ValueError):
        call(db)
    assert db.list_runs() == []


def test_sql_injection_strings_are_stored_literally(db) -> None:
    evil = "x'); DROP TABLE portfolios; --"
    pid = db.save_portfolio(evil, {"A": 1.0})
    rid = db.save_run("risk", {"note": evil}, {"p": evil}, pid, label=evil, disclaimer=evil)
    assert db.get_portfolio_by_name(evil)["id"] == pid
    run = db.get_run(rid)
    assert run["label"] == evil and run["results"]["note"] == evil and run["disclaimer"] == evil
    assert db.list_portfolios()[0]["name"] == evil
    assert db._conn.execute("SELECT count(*) FROM portfolios").fetchone()[0] == 1


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
def test_nan_inf_and_numpy_types_become_strict_json(db) -> None:
    payload = {
        "nan": float("nan"), "inf": float("inf"), "ninf": -np.inf, "np_f": np.float64(1.25), "np_i": np.int64(7),
        "np_b": np.bool_(True), "none": None, "arr": np.array([1.0, np.nan, 3.0]), "t": (1, 2), "s": {3, 1, 2},
        "ts": pd.Timestamp("2024-03-01"), "ts2": pd.Timestamp("2024-03-01 13:30"), 5: "int key",
    }
    rid = db.save_run("risk", payload)
    r = db.get_run(rid)["results"]
    assert r["nan"] is None and r["inf"] is None and r["ninf"] is None
    assert r["np_f"] == 1.25 and r["np_i"] == 7 and r["np_b"] is True and r["none"] is None
    assert r["arr"] == [1.0, None, 3.0] and r["t"] == [1, 2] and r["s"] == [1, 2, 3]
    assert r["ts"] == "2024-03-01" and r["ts2"] == "2024-03-01T13:30:00" and r["5"] == "int key"


def test_unsupported_types_raise_type_error(db) -> None:
    with pytest.raises(TypeError, match="Cannot serialise"):
        to_jsonable({"f": lambda: 1})
    with pytest.raises(TypeError):
        db.save_run("risk", {"o": object()})
    assert db.list_runs() == []


def test_dataframe_and_series_round_trip_exactly(db) -> None:
    idx = pd.bdate_range("2024-01-01", periods=4, name="Date")
    df = pd.DataFrame({
        "f": [1.5, np.nan, 3.25, 4.0], "i": [1, 2, 3, 4], "b": [True, False, True, True],
        "d": pd.to_datetime(["2024-01-02", "2024-02-03", "2024-03-04", "2024-04-05"]), "s": ["a", "b", "c", "d"],
    }, index=idx)
    plain = pd.DataFrame({"x": [0.1, 0.2]}, index=pd.Index([-0.2, -0.1], name="shock"))
    ser = pd.Series([1.0, 2.5, np.nan], index=pd.bdate_range("2024-05-01", periods=3), name="eq")
    empty = pd.DataFrame(columns=["a", "b"], index=pd.DatetimeIndex([], name="Date"))
    rid = db.save_run("risk", {"df": df, "plain": plain, "ser": ser, "empty": empty})
    out = db.get_run(rid)["results"]
    pd.testing.assert_frame_equal(out["df"], df, check_freq=False, check_dtype=False)
    assert out["df"]["i"].dtype == np.int64 and out["df"]["b"].dtype == bool
    assert pd.api.types.is_datetime64_any_dtype(out["df"]["d"]) and out["df"].index.name == "Date"
    pd.testing.assert_frame_equal(out["plain"], plain, check_freq=False)
    assert out["plain"].index.tolist() == [-0.2, -0.1]
    pd.testing.assert_series_equal(out["ser"], ser, check_freq=False, check_dtype=False)
    assert out["empty"].empty and list(out["empty"].columns) == ["a", "b"]
    assert from_payload({"a": [1, {"__type__": "series", "name": None, "index": [0], "index_kind": "plain",
                                    "dtype": "float", "values": [None]}]})["a"][1].isna().all()


def test_oversize_payload_rejected_and_rolled_back(db, monkeypatch) -> None:
    monkeypatch.setattr(config, "MAX_STORED_RESULT_BYTES", 200)
    with pytest.raises(ValueError, match="storage limit"):
        db.save_run("risk", {"blob": list(range(1000))})
    assert db.list_runs() == []


def test_failed_insert_rolls_back_atomically(db, monkeypatch) -> None:
    pid = db.save_portfolio("p", {"A": 1.0})

    def boom(*_a, **_k):
        raise RuntimeError("clock failure")

    monkeypatch.setattr(db, "_now", boom)
    with pytest.raises(RuntimeError):
        db.save_run("risk", {"v": 1}, portfolio_id=pid)
    monkeypatch.undo()
    assert db.list_runs() == []
    assert db.save_run("risk", {"v": 1}, portfolio_id=pid) >= 1  # connection still healthy


# ---------------------------------------------------------------------------
# Real engine results round trip
# ---------------------------------------------------------------------------
def test_risk_report_round_trip(db, real) -> None:
    rid = db.save_risk_report(real["report"], label="core")
    run = db.get_run(rid)
    expected = real["report"].to_dict()
    assert run["kind"] == "risk" and run["label"] == "core"
    for k, v in expected.items():
        if isinstance(v, float):
            assert run["results"][k] == v, k
    assert run["results"]["warnings"] == expected["warnings"]


def test_backtest_round_trip_is_exact_and_curves_optional(db, real) -> None:
    bt = real["bt"]
    rid = db.save_backtest(bt)
    r = db.get_run(rid)["results"]
    pd.testing.assert_series_equal(r["strategy_equity"], bt.strategy_equity, check_freq=False, check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(r["benchmark_equity"], bt.benchmark_equity, check_freq=False, check_names=False, check_dtype=False)
    pd.testing.assert_frame_equal(r["trades"].reset_index(drop=True), bt.trades.reset_index(drop=True),
                                  check_dtype=False, check_freq=False)
    assert r["metrics"]["n_trades"] == bt.metrics["n_trades"]
    assert r["strategy_report"]["cagr"] == bt.strategy_report.cagr
    assert "past performance" in db.get_run(rid)["disclaimer"]
    slim = db.get_run(db.save_backtest(bt, include_curves=False))["results"]
    assert "strategy_equity" not in slim and "trades" in slim


def test_monte_carlo_round_trip_stores_bands_not_paths(db, real) -> None:
    mc = real["mc"]
    run = db.get_run(db.save_monte_carlo(mc, label="seed 42"))
    pd.testing.assert_frame_equal(run["results"]["bands"], mc.bands, check_dtype=False, check_freq=False)
    assert run["results"]["summary"]["terminal_median"] == mc.summary["terminal_median"]
    assert run["results"]["summary"]["drift_ci_95_annual"] == list(mc.summary["drift_ci_95_annual"])
    assert "paths" not in run["results"] and run["disclaimer"] == "Model-based scenarios, not predictions."
    assert run["params"]["seed"] == 42


def test_stress_and_anomaly_round_trip(db, real) -> None:
    st, an = real["st"], real["an"]
    s = db.get_run(db.save_stress_test(st))
    for name in ("betas", "market_shocks", "market_shock_contributions", "vol_shocks", "scenario_asset_returns"):
        pd.testing.assert_frame_equal(s["results"][name], getattr(st, name), check_dtype=False, check_freq=False)
    hs = s["results"]["historical_scenarios"]
    assert hs["start"].tolist() == st.historical_scenarios["start"].tolist()
    assert hs["constant_weight_return"].tolist() == st.historical_scenarios["constant_weight_return"].tolist()
    assert s["results"]["portfolio_beta"] == st.portfolio_beta
    assert s["disclaimer"] == "Hypothetical stress scenarios, not predictions."
    a = db.get_run(db.save_anomaly(an))
    pd.testing.assert_frame_equal(a["results"]["flagged"], an.flagged, check_dtype=False, check_freq=False)
    assert a["params"]["random_state"] == 42 and a["params"]["fit_end"] is None
    assert a["disclaimer"].startswith("Descriptive flags")


def test_payload_builders_reject_wrong_types() -> None:
    for fn in (dbm.risk_payload, dbm.backtest_payload, dbm.monte_carlo_payload, dbm.stress_payload, dbm.anomaly_payload):
        with pytest.raises(ValueError, match="must be"):
            fn(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------
def test_concurrent_writes_from_threads_are_all_stored(tmp_path) -> None:
    with Database(tmp_path / "t.db") as d:
        pid = d.save_portfolio("p", {"A": 1.0})
        errors: list[BaseException] = []

        def work(k: int) -> None:
            try:
                for j in range(10):
                    d.save_run("risk", {"k": k, "j": j}, portfolio_id=pid)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert not errors
        runs = d.list_runs(limit=1000)
        assert len(runs) == 80 and len({r["id"] for r in runs}) == 80
