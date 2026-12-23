"""SQLite persistence for saved portfolios and analysis runs (stdlib ``sqlite3`` only).

Design (``docs/methodology.md`` Section 15):
  - Two tables: ``portfolios`` (name, mode, capital, validated weights) and ``analysis_runs``
    (kind, label, parameters, results, disclaimer, UTC timestamp). Deleting a portfolio
    cascades to its runs; runs may also be stored without a portfolio.
  - Every statement uses bound parameters. Table and column names are never built from input.
  - Payloads are JSON. ``NaN`` and ``inf`` are stored as ``null`` (strict JSON), pandas objects
    are stored with a type tag and re-hydrated by :func:`from_payload`, and every payload is
    capped at ``config.MAX_STORED_RESULT_BYTES``.
  - Large simulation arrays (Monte Carlo paths, full feature tables) are deliberately not stored;
    only summaries, percentile bands and flagged tables are.
  - The schema version lives in ``PRAGMA user_version``. A database from a newer version is
    refused instead of being opened and possibly corrupted.
  - No credentials are stored or read. The path comes from the argument, the
    ``QUANTEDGE_DB_PATH`` environment variable, or ``config.DEFAULT_DB_PATH``.
"""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Iterator, Mapping
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config
from ml.anomaly_detection import AnomalyResult
from portfolio.allocation import validate_weights
from portfolio.portfolio_manager import normalize_weights_input
from risk.risk_report import RiskReport
from risk.stress_testing import StressTestResult
from simulation.monte_carlo import MonteCarloResult
from strategies.backtester import BacktestResult

RUN_KINDS: tuple[str, ...] = ("risk", "backtest", "monte_carlo", "stress", "anomaly")
PORTFOLIO_MODES: tuple[str, ...] = ("constant_weight", "buy_and_hold")
MAX_NAME_LENGTH: int = 100
MAX_LABEL_LENGTH: int = 200
MAX_LIST_LIMIT: int = 1000

_SCHEMA_V1 = """
CREATE TABLE portfolios (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL UNIQUE,
    mode            TEXT    NOT NULL CHECK (mode IN ('constant_weight', 'buy_and_hold')),
    initial_capital REAL    NOT NULL CHECK (initial_capital > 0),
    weights_json    TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL
);
CREATE TABLE analysis_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER REFERENCES portfolios(id) ON DELETE CASCADE,
    kind         TEXT NOT NULL CHECK (kind IN ('risk', 'backtest', 'monte_carlo', 'stress', 'anomaly')),
    label        TEXT NOT NULL DEFAULT '',
    params_json  TEXT NOT NULL,
    results_json TEXT NOT NULL,
    disclaimer   TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);
CREATE INDEX idx_runs_portfolio ON analysis_runs (portfolio_id, created_at);
CREATE INDEX idx_runs_kind ON analysis_runs (kind, created_at);
"""


# ---------------------------------------------------------------------------
# JSON-safe serialisation
# ---------------------------------------------------------------------------
def _iso(ts: Any) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    if t == t.normalize():
        return t.strftime("%Y-%m-%d")
    return t.isoformat()


def _dtype_kind(dtype: Any) -> str:
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "object"


def to_jsonable(obj: Any) -> Any:
    """Convert numpy, pandas and dataclass objects to strict-JSON-compatible structures.

    ``NaN`` and ``inf`` become ``None``. Mapping keys become strings. A ``DataFrame`` or
    ``Series`` becomes a type-tagged dict that :func:`from_payload` can rebuild.

    Raises:
        TypeError: For an object type that has no defined conversion (never falls back to ``repr``).
    """
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime, date, np.datetime64)):
        return None if pd.isna(obj) else _iso(obj)
    if obj is pd.NaT:
        return None
    if isinstance(obj, pd.DataFrame):
        return {
            "__type__": "dataframe",
            "columns": [to_jsonable(c) for c in obj.columns],
            "index": [to_jsonable(i) for i in obj.index],
            "index_kind": "datetime" if isinstance(obj.index, pd.DatetimeIndex) else "plain",
            "index_name": None if obj.index.name is None else str(obj.index.name),
            "dtypes": [_dtype_kind(t) for t in obj.dtypes],
            "data": [[to_jsonable(v) for v in row] for row in obj.itertuples(index=False, name=None)],
        }
    if isinstance(obj, pd.Series):
        return {
            "__type__": "series",
            "name": None if obj.name is None else str(obj.name),
            "index": [to_jsonable(i) for i in obj.index],
            "index_kind": "datetime" if isinstance(obj.index, pd.DatetimeIndex) else "plain",
            "dtype": _dtype_kind(obj.dtype),
            "values": [to_jsonable(v) for v in obj.tolist()],
        }
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else obj
        return [to_jsonable(v) for v in items]
    raise TypeError(f"Cannot serialise object of type {type(obj).__name__}.")


def from_payload(obj: Any) -> Any:
    """Rebuild pandas objects from the type-tagged dicts produced by :func:`to_jsonable`."""
    if isinstance(obj, list):
        return [from_payload(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    tag = obj.get("__type__")
    if tag == "dataframe":
        idx = pd.DatetimeIndex(pd.to_datetime(obj["index"])) if obj["index_kind"] == "datetime" else pd.Index(obj["index"])
        idx.name = obj.get("index_name")
        df = pd.DataFrame(obj["data"], columns=obj["columns"], index=idx)
        if not obj["data"]:
            df = pd.DataFrame(columns=obj["columns"], index=idx)
        for col, kind in zip(obj["columns"], obj["dtypes"]):
            df[col] = _cast(df[col], kind)
        return df
    if tag == "series":
        idx = pd.DatetimeIndex(pd.to_datetime(obj["index"])) if obj["index_kind"] == "datetime" else pd.Index(obj["index"])
        return _cast(pd.Series(obj["values"], index=idx, name=obj["name"]), obj["dtype"])
    return {k: from_payload(v) for k, v in obj.items()}


def _cast(s: pd.Series, kind: str) -> pd.Series:
    if kind == "float":
        return pd.to_numeric(s, errors="coerce").astype("float64")
    if kind == "int":
        return s.astype("int64")
    if kind == "bool":
        return s.astype("bool")
    if kind == "datetime":
        return pd.to_datetime(s)
    return s


def _dumps(payload: Any, what: str) -> str:
    text = json.dumps(to_jsonable(payload), allow_nan=False, separators=(",", ":"))
    size = len(text.encode("utf-8"))
    if size > config.MAX_STORED_RESULT_BYTES:
        raise ValueError(
            f"{what} is {size:,} bytes, above the {config.MAX_STORED_RESULT_BYTES:,}-byte storage limit."
        )
    return text


# ---------------------------------------------------------------------------
# Payload builders (what gets stored for each analysis)
# ---------------------------------------------------------------------------
def risk_payload(report: RiskReport) -> dict[str, Any]:
    """Metrics and warnings of a :class:`RiskReport`."""
    if not isinstance(report, RiskReport):
        raise ValueError("report must be a RiskReport.")
    return report.to_dict()


def backtest_payload(result: BacktestResult, include_curves: bool = True) -> dict[str, Any]:
    """Parameters, metrics, both risk reports, trades and (optionally) both equity curves."""
    if not isinstance(result, BacktestResult):
        raise ValueError("result must be a BacktestResult.")
    out: dict[str, Any] = {
        "params": result.params,
        "metrics": result.metrics,
        "strategy_report": result.strategy_report.to_dict(),
        "benchmark_report": result.benchmark_report.to_dict(),
        "trades": result.trades,
        "warnings": list(result.warnings),
    }
    if include_curves:
        out["strategy_equity"] = result.strategy_equity
        out["benchmark_equity"] = result.benchmark_equity
    return out


def monte_carlo_payload(result: MonteCarloResult) -> dict[str, Any]:
    """Parameters, summary and percentile bands. Simulated paths are not stored."""
    if not isinstance(result, MonteCarloResult):
        raise ValueError("result must be a MonteCarloResult.")
    return {
        "params": result.params,
        "summary": result.summary,
        "bands": result.bands,
        "warnings": list(result.warnings),
        "disclaimer": result.disclaimer,
    }


def stress_payload(result: StressTestResult) -> dict[str, Any]:
    """All stress-test tables, the portfolio beta and parameters."""
    if not isinstance(result, StressTestResult):
        raise ValueError("result must be a StressTestResult.")
    return {
        "portfolio_beta": result.portfolio_beta,
        "betas": result.betas,
        "market_shocks": result.market_shocks,
        "market_shock_contributions": result.market_shock_contributions,
        "vol_shocks": result.vol_shocks,
        "historical_scenarios": result.historical_scenarios,
        "scenario_asset_returns": result.scenario_asset_returns,
        "empirical_worst": result.empirical_worst,
        "params": result.params,
        "warnings": list(result.warnings),
        "disclaimer": result.disclaimer,
    }


def anomaly_payload(result: AnomalyResult) -> dict[str, Any]:
    """Parameters and the flagged-days table. Full feature and score tables are not stored."""
    if not isinstance(result, AnomalyResult):
        raise ValueError("result must be an AnomalyResult.")
    return {
        "params": result.params,
        "flagged": result.flagged,
        "warnings": list(result.warnings),
        "disclaimer": result.disclaimer,
    }


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def resolve_db_path(path: str | os.PathLike[str] | None = None) -> str:
    """Resolve the database location (``":memory:"`` is passed through unchanged)."""
    raw: Any = path if path is not None else os.environ.get("QUANTEDGE_DB_PATH") or config.DEFAULT_DB_PATH
    if str(raw) == ":memory:":
        return ":memory:"
    p = Path(raw)
    if not p.is_absolute():
        p = config.BASE_DIR / p
    return str(p)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Database:
    """Thin, thread-safe wrapper around one SQLite connection.

    Use as a context manager or call :meth:`close`. All write methods commit atomically.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self._path = resolve_db_path(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._now = now_fn or _utc_now
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema()
        except Exception:
            self._conn.close()
            raise

    # -- lifecycle ----------------------------------------------------------
    @property
    def path(self) -> str:
        return self._path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        # A per-session database is dropped when its session ends; close it instead of leaking the handle.
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # interpreter shutdown or already closed
                pass

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def _init_schema(self) -> None:
        with self._lock:
            version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if version > config.DB_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than the supported "
                    f"version {config.DB_SCHEMA_VERSION}; refusing to open it."
                )
            if version == 0:
                self._conn.executescript("BEGIN;" + _SCHEMA_V1 + f"PRAGMA user_version = {int(config.DB_SCHEMA_VERSION)};COMMIT;")

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    # -- portfolios ---------------------------------------------------------
    @staticmethod
    def _clean_name(name: Any, what: str, max_len: int, allow_empty: bool = False) -> str:
        if not isinstance(name, str):
            raise ValueError(f"{what} must be a string, got {type(name).__name__}.")
        n = name.strip()
        if not n and not allow_empty:
            raise ValueError(f"{what} cannot be empty.")
        if len(n) > max_len:
            raise ValueError(f"{what} is longer than {max_len} characters.")
        return n

    def save_portfolio(
        self,
        name: str,
        weights: Mapping[str, float] | pd.Series,
        mode: str = "constant_weight",
        initial_capital: float = 10_000.0,
        overwrite: bool = False,
    ) -> int:
        """Store a validated long-only portfolio and return its id.

        Weights must sum to 1 (never renormalised). An existing name raises ``ValueError``
        unless ``overwrite=True``, which updates the row in place and keeps its id and runs.
        """
        clean_name = self._clean_name(name, "name", MAX_NAME_LENGTH)
        if mode not in PORTFOLIO_MODES:
            raise ValueError(f"mode must be one of {PORTFOLIO_MODES}, got {mode!r}.")
        if isinstance(initial_capital, bool) or not isinstance(initial_capital, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(initial_capital)) or float(initial_capital) <= 0.0:
            raise ValueError(f"initial_capital must be a finite positive number, got {initial_capital!r}.")
        weights_map, assets = normalize_weights_input(weights)
        w = validate_weights(weights_map, assets)
        weights_json = _dumps({a: float(w[a]) for a in assets}, "weights")
        now = self._now()
        with self._tx() as c:
            row = c.execute("SELECT id FROM portfolios WHERE name = ?", (clean_name,)).fetchone()
            if row is not None:
                if not overwrite:
                    raise ValueError(f"A portfolio named {clean_name!r} already exists; pass overwrite=True to replace it.")
                c.execute(
                    "UPDATE portfolios SET mode = ?, initial_capital = ?, weights_json = ?, updated_at = ? WHERE id = ?",
                    (mode, float(initial_capital), weights_json, now, row["id"]),
                )
                return int(row["id"])
            cur = c.execute(
                "INSERT INTO portfolios (name, mode, initial_capital, weights_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (clean_name, mode, float(initial_capital), weights_json, now, now),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _portfolio_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "mode": row["mode"],
            "initial_capital": float(row["initial_capital"]),
            "weights": json.loads(row["weights_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_portfolio(self, portfolio_id: int) -> dict[str, Any] | None:
        """Return a portfolio dict (``weights`` is a plain dict) or ``None``."""
        pid = self._valid_id(portfolio_id, "portfolio_id")
        with self._lock:
            row = self._conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        return None if row is None else self._portfolio_row(row)

    def get_portfolio_by_name(self, name: str) -> dict[str, Any] | None:
        clean_name = self._clean_name(name, "name", MAX_NAME_LENGTH)
        with self._lock:
            row = self._conn.execute("SELECT * FROM portfolios WHERE name = ?", (clean_name,)).fetchone()
        return None if row is None else self._portfolio_row(row)

    def list_portfolios(self) -> list[dict[str, Any]]:
        """All portfolios, oldest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM portfolios ORDER BY id").fetchall()
        return [self._portfolio_row(r) for r in rows]

    def delete_portfolio(self, portfolio_id: int) -> bool:
        """Delete a portfolio and (by cascade) all of its runs. Returns whether a row existed."""
        pid = self._valid_id(portfolio_id, "portfolio_id")
        with self._tx() as c:
            return c.execute("DELETE FROM portfolios WHERE id = ?", (pid,)).rowcount > 0

    # -- runs ---------------------------------------------------------------
    @staticmethod
    def _valid_id(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        return int(value)

    def save_run(
        self,
        kind: str,
        results: Any,
        params: Any = None,
        portfolio_id: int | None = None,
        label: str = "",
        disclaimer: str = "",
    ) -> int:
        """Store one analysis run and return its id.

        Args:
            kind: One of :data:`RUN_KINDS`.
            results: JSON-serialisable result payload (see the ``*_payload`` builders).
            params: Parameters used (any serialisable object); defaults to ``{}``.
            portfolio_id: Optional owning portfolio (must exist).
            label: Free text (<= 200 characters).
            disclaimer: Mandatory disclaimer text of the analysis, stored with the run.
        """
        if kind not in RUN_KINDS:
            raise ValueError(f"kind must be one of {RUN_KINDS}, got {kind!r}.")
        lab = self._clean_name(label, "label", MAX_LABEL_LENGTH, allow_empty=True)
        if not isinstance(disclaimer, str):
            raise ValueError("disclaimer must be a string.")
        pid = None if portfolio_id is None else self._valid_id(portfolio_id, "portfolio_id")
        results_json = _dumps(results, "results")
        params_json = _dumps({} if params is None else params, "params")
        with self._tx() as c:
            if pid is not None and c.execute("SELECT 1 FROM portfolios WHERE id = ?", (pid,)).fetchone() is None:
                raise ValueError(f"No portfolio with id {pid}.")
            cur = c.execute(
                "INSERT INTO analysis_runs (portfolio_id, kind, label, params_json, results_json, disclaimer, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (pid, kind, lab, params_json, results_json, disclaimer, self._now()),
            )
            return int(cur.lastrowid)

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        """Return a run with parsed ``params`` and re-hydrated ``results`` (pandas objects), or ``None``."""
        rid = self._valid_id(run_id, "run_id")
        with self._lock:
            row = self._conn.execute("SELECT * FROM analysis_runs WHERE id = ?", (rid,)).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "portfolio_id": row["portfolio_id"],
            "kind": row["kind"],
            "label": row["label"],
            "params": from_payload(json.loads(row["params_json"])),
            "results": from_payload(json.loads(row["results_json"])),
            "disclaimer": row["disclaimer"],
            "created_at": row["created_at"],
        }

    def list_runs(
        self,
        kind: str | None = None,
        portfolio_id: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Newest-first run headers (no payloads), optionally filtered by kind and portfolio."""
        if kind is not None and kind not in RUN_KINDS:
            raise ValueError(f"kind must be one of {RUN_KINDS}, got {kind!r}.")
        if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or not 1 <= limit <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be an integer in [1, {MAX_LIST_LIMIT}], got {limit!r}.")
        pid = None if portfolio_id is None else self._valid_id(portfolio_id, "portfolio_id")
        sql = "SELECT id, portfolio_id, kind, label, disclaimer, created_at FROM analysis_runs"
        clauses: list[str] = []
        args: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            args.append(kind)
        if pid is not None:
            clauses.append("portfolio_id = ?")
            args.append(pid)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def delete_run(self, run_id: int) -> bool:
        rid = self._valid_id(run_id, "run_id")
        with self._tx() as c:
            return c.execute("DELETE FROM analysis_runs WHERE id = ?", (rid,)).rowcount > 0

    # -- convenience savers -------------------------------------------------
    def save_risk_report(self, report: RiskReport, portfolio_id: int | None = None, label: str = "") -> int:
        return self.save_run("risk", risk_payload(report), {"mode": report.mode, "rf_annual": report.rf_annual,
                                                             "confidence": report.confidence}, portfolio_id, label)

    def save_backtest(self, result: BacktestResult, portfolio_id: int | None = None, label: str = "",
                      include_curves: bool = True) -> int:
        return self.save_run("backtest", backtest_payload(result, include_curves), result.params, portfolio_id, label,
                             "Backtest on historical data; past performance does not guarantee future results.")

    def save_monte_carlo(self, result: MonteCarloResult, portfolio_id: int | None = None, label: str = "") -> int:
        return self.save_run("monte_carlo", monte_carlo_payload(result), result.params, portfolio_id, label,
                             result.disclaimer)

    def save_stress_test(self, result: StressTestResult, portfolio_id: int | None = None, label: str = "") -> int:
        return self.save_run("stress", stress_payload(result), result.params, portfolio_id, label, result.disclaimer)

    def save_anomaly(self, result: AnomalyResult, portfolio_id: int | None = None, label: str = "") -> int:
        return self.save_run("anomaly", anomaly_payload(result), result.params, portfolio_id, label, result.disclaimer)
