"""Side-by-side comparison of pre-declared moving-average strategies (``docs/methodology.md`` Section 16).

This module runs the existing backtester once per strategy on the *same* prices, weights, costs,
capital and risk-free rate, and lines the results up next to the Buy & Hold benchmark. It is
deliberately not an optimiser:

  - the strategies are supplied by the caller (the presets in ``config.COMPARISON_PRESETS`` are
    conventional pairs fixed in advance), nothing is searched or tuned;
  - nothing is ranked and no "best" strategy is named;
  - comparing more than one configuration on one dataset is a multiple-comparison problem, and
    the result says so.

Complexity: ``O(K * T * A)`` for ``K`` strategies, ``T`` dates and ``A`` assets.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import config
from risk.risk_report import RiskReport
from strategies.backtester import BacktestResult, run_backtest
from strategies.moving_average import MovingAverageCrossover

DISCLAIMER: str = (
    "Backtest on historical data; past performance does not guarantee future results. "
    "Strategies were fixed in advance, not optimised, and are not ranked."
)

TABLE_COLUMNS: tuple[str, ...] = (
    "total_return", "cagr", "annualised_volatility", "sharpe", "sortino", "max_drawdown", "calmar",
    "final_value", "n_trades", "win_rate", "exposure", "total_cost_drag", "annualised_turnover",
)


@dataclass
class ComparisonResult:
    """Output of :func:`compare_strategies`.

    Attributes:
        results: Full :class:`BacktestResult` per strategy name, in the order supplied.
        table: One row per strategy followed by the benchmark row; columns are ``TABLE_COLUMNS``.
            Trade-based columns are ``NaN`` for the benchmark, which has no trades.
        equity: Equity curves (strategies then benchmark) on the shared date index.
        params: Shared run parameters plus each strategy's windows and lag.
        warnings: Multiple-comparison note and any engine warnings, prefixed with the strategy name.
        disclaimer: Mandatory label.
    """

    results: dict[str, BacktestResult]
    table: pd.DataFrame
    equity: pd.DataFrame
    params: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER


def _validate_strategies(strategies: Mapping[str, MovingAverageCrossover]) -> dict[str, MovingAverageCrossover]:
    if not isinstance(strategies, Mapping) or len(strategies) == 0:
        raise ValueError("strategies must be a non-empty mapping of name -> MovingAverageCrossover.")
    if len(strategies) > config.MAX_COMPARED_STRATEGIES:
        raise ValueError(
            f"At most {config.MAX_COMPARED_STRATEGIES} strategies can be compared, got {len(strategies)}."
        )
    clean: dict[str, MovingAverageCrossover] = {}
    seen_configs: dict[tuple[int, int, int], str] = {}
    for raw_name, strat in strategies.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Strategy names must be non-empty strings, got {raw_name!r}.")
        name = raw_name.strip()
        if name == config.BENCHMARK_LABEL:
            raise ValueError(f"'{config.BENCHMARK_LABEL}' is reserved for the benchmark.")
        if name in clean:
            raise ValueError(f"Duplicate strategy name: {name!r}.")
        if not isinstance(strat, MovingAverageCrossover):
            raise ValueError(f"Strategy {name!r} must be a MovingAverageCrossover, got {type(strat).__name__}.")
        key = (strat.short_window, strat.long_window, strat.execution_lag)
        if key in seen_configs:
            raise ValueError(
                f"Strategies {seen_configs[key]!r} and {name!r} have identical settings {key}; "
                "a duplicate adds no information."
            )
        seen_configs[key] = name
        clean[name] = strat
    return clean


def presets(names: list[str] | None = None) -> dict[str, MovingAverageCrossover]:
    """Build strategies from ``config.COMPARISON_PRESETS`` (all of them, or the named subset)."""
    chosen = list(config.COMPARISON_PRESETS) if names is None else list(names)
    unknown = [n for n in chosen if n not in config.COMPARISON_PRESETS]
    if unknown:
        raise ValueError(f"Unknown preset(s): {unknown}. Available: {list(config.COMPARISON_PRESETS)}.")
    return {n: MovingAverageCrossover(*config.COMPARISON_PRESETS[n]) for n in chosen}


def _row(report: RiskReport, equity: pd.Series, metrics: Mapping[str, Any] | None) -> dict[str, float]:
    m = metrics or {}
    nan = float("nan")
    return {
        "total_return": report.total_return,
        "cagr": report.cagr,
        "annualised_volatility": report.annualised_volatility,
        "sharpe": report.sharpe,
        "sortino": report.sortino,
        "max_drawdown": report.max_drawdown,
        "calmar": report.calmar,
        "final_value": float(equity.iloc[-1]),
        "n_trades": float(m["n_trades"]) if metrics else nan,
        "win_rate": float(m["win_rate"]) if metrics else nan,
        "exposure": float(m["exposure"]) if metrics else 1.0,
        "total_cost_drag": float(m["total_cost_drag"]) if metrics else nan,
        "annualised_turnover": float(m["annualised_turnover"]) if metrics else nan,
    }


def compare_strategies(
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    strategies: Mapping[str, MovingAverageCrossover] | None = None,
    cost_bps: float = config.TRANSACTION_COST_BPS,
    initial_capital: float = 10_000.0,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
) -> ComparisonResult:
    """Backtest each strategy on identical inputs and tabulate them next to Buy & Hold.

    Args:
        prices: Cleaned, strictly positive price DataFrame.
        weights: Long-only weights summing to 1 (validated by the backtester, never renormalised).
        strategies: Name -> :class:`MovingAverageCrossover`. Defaults to every preset in
            ``config.COMPARISON_PRESETS``.
        cost_bps, initial_capital, rf_annual: Passed unchanged to :func:`run_backtest` for every
            strategy, so differences between rows come only from the strategy settings.

    Returns:
        :class:`ComparisonResult`. Inputs are not modified.

    Raises:
        ValueError: On invalid strategies, or if any backtest rejects the inputs (the message names
            the strategy that failed).
    """
    strats = _validate_strategies(presets() if strategies is None else strategies)

    results: dict[str, BacktestResult] = {}
    for name, strat in strats.items():
        try:
            results[name] = run_backtest(prices, weights, strat, cost_bps, initial_capital, rf_annual)
        except ValueError as exc:
            raise ValueError(f"Strategy {name!r}: {exc}") from exc

    first = next(iter(results.values()))
    bench_label = config.BENCHMARK_LABEL
    rows = {n: _row(r.strategy_report, r.strategy_equity, r.metrics) for n, r in results.items()}
    rows[bench_label] = _row(first.benchmark_report, first.benchmark_equity, None)
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(TABLE_COLUMNS))

    equity = pd.DataFrame({n: r.strategy_equity for n, r in results.items()})
    equity[bench_label] = first.benchmark_equity

    notes: list[str] = []
    if len(results) > 1:
        notes.append(
            f"{len(results)} strategy settings were compared on the same data. The best-looking one "
            "in-sample is biased upward (selection bias), so treat the differences as descriptive, "
            "not as evidence that one setting will do better out of sample."
        )
    for name, r in results.items():
        notes.extend(f"{name}: {w}" for w in r.warnings)
    seen: set[str] = set()
    warnings = [w for w in notes if not (w in seen or seen.add(w))]

    params: dict[str, Any] = {
        "cost_bps": float(first.params["cost_bps"]),
        "initial_capital": float(first.params["initial_capital"]),
        "rf_annual": float(first.params["rf_annual"]),
        "strategies": {n: {"short_window": s.short_window, "long_window": s.long_window,
                           "execution_lag": s.execution_lag} for n, s in strats.items()},
        "n_observations": int(len(first.strategy_returns)),
    }
    return ComparisonResult(results=results, table=table, equity=equity, params=params, warnings=warnings)
