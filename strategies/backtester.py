"""Vectorised backtesting engine following locked QuantEdge Section 8 rules.

Key conventions (``docs/methodology.md`` Section 8):
  - Per-asset long/flat strategy return with additive one-way transaction cost:
    ``R_strat,i,t = pos_i,t * R_i,t - c * |pos_i,t - pos_i,t-1|``
  - Portfolio strategy return restores target weights daily (frictionless):
    ``R_strat,p,t = sum_i w_i * R_strat,i,t``
  - Buy & Hold benchmark uses identical dates, weights, and starting capital,
    charging entry cost ``c`` once on the first return day and no exit cost.
  - Equity curves include ``V0`` at the first price date.
  - Complexity: ``O(T * A)`` time and memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

import config
from core.returns import simple_returns
from portfolio.allocation import validate_weights
from portfolio.portfolio_manager import normalize_weights_input
from risk.drawdown import equity_from_returns
from risk.risk_report import RiskReport, build_risk_report_from_returns
from strategies.moving_average import MovingAverageCrossover
from strategies.signals import validate_prices_frame

_TRADE_COLUMNS: list[str] = [
    "asset",
    "entry_date",
    "first_held_date",
    "exit_date",
    "exit_cost_date",
    "entry_price",
    "exit_price",
    "gross_return",
    "net_return",
    "bars_held",
    "open",
]


@dataclass
class BacktestResult:
    """Complete output of :func:`run_backtest`.

    Attributes:
        params: Run parameters (windows, lag, cost_bps, initial_capital, rf_annual, weights).
        positions: Lagged positions DataFrame ``{0.0, 1.0}`` aligned to price dates.
        asset_strategy_returns: Per-asset net simple returns DataFrame (index ``t=1..T``).
        strategy_returns: Weighted portfolio net simple returns Series.
        benchmark_returns: Buy & Hold benchmark net simple returns Series.
        strategy_equity: Strategy equity curve including ``V0`` at ``t0``.
        benchmark_equity: Benchmark equity curve including ``V0`` at ``t0``.
        trades: Per-asset trade log DataFrame.
        metrics: Strategy summary metrics (``n_trades``, ``win_rate``,
            ``profit_factor``, ``exposure``, ``total_cost_drag``,
            ``annualised_turnover``, ``total_turnover``, ``n_open_trades``).
        strategy_report: Phase 3 :class:`RiskReport` for the strategy.
        benchmark_report: Phase 3 :class:`RiskReport` for the benchmark.
        warnings: Non-blocking diagnostic warnings.
    """

    params: dict[str, Any]
    positions: pd.DataFrame
    asset_strategy_returns: pd.DataFrame
    strategy_returns: pd.Series
    benchmark_returns: pd.Series
    strategy_equity: pd.Series
    benchmark_equity: pd.Series
    trades: pd.DataFrame
    metrics: dict[str, Any]
    strategy_report: RiskReport
    benchmark_report: RiskReport
    warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Return a concise summary stating strategy parameters, lag, and costs."""
        p = self.params
        return (
            f"BacktestResult("
            f"SMA={p['short_window']}/{p['long_window']}, "
            f"execution_lag={p['execution_lag']}, "
            f"cost_bps={p['cost_bps']}, "
            f"initial_capital={p['initial_capital']:,.2f}, "
            f"strategy_final={float(self.strategy_equity.iloc[-1]):,.2f}, "
            f"benchmark_final={float(self.benchmark_equity.iloc[-1]):,.2f}, "
            f"n_trades={self.metrics['n_trades']}, "
            f"exposure={self.metrics['exposure']:.2%}, "
            f"cost_drag={self.metrics['total_cost_drag']:.4%})"
        )


def _validate_cost_bps(cost_bps: float) -> float:
    """Ensure transaction cost in bps is numeric, finite, and non-negative."""
    if isinstance(cost_bps, bool):
        raise ValueError(f"cost_bps must be numeric, got bool ({cost_bps!r}).")
    try:
        val = float(cost_bps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cost_bps must be numeric, got {cost_bps!r}.") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps!r}.")
    return val


def _validate_capital(initial_capital: float) -> float:
    """Ensure initial capital is finite and strictly positive."""
    if isinstance(initial_capital, bool):
        raise ValueError(
            f"initial_capital must be numeric, got bool ({initial_capital!r})."
        )
    try:
        val = float(initial_capital)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"initial_capital must be numeric, got {initial_capital!r}."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"initial_capital must be finite and > 0, got {initial_capital!r}."
        )
    return val


def _extract_trades(
    selected_prices: pd.DataFrame,
    positions: pd.DataFrame,
    asset_strategy_returns: pd.DataFrame,
    assets: list[str],
) -> pd.DataFrame:
    """Extract per-asset round-trip and open trades in ``O(T * A)`` time.

    Definitions:
      - A trade opens on return day ``t`` where ``pos_t == 1`` and ``pos_{t-1} == 0``:
        ``entry_date = dates[t - 1]`` (date of the execution close ``entry_price = P_{t-1}``)
        and ``first_held_date = dates[t]`` (first return day with ``pos = 1``).
      - A closed trade exits on return day ``t`` where ``pos_t == 0`` and
        ``pos_{t-1} == 1``: ``exit_date = dates[t - 1]`` (date of ``exit_price = P_{t-1}``)
        and ``exit_cost_date = dates[t]`` (the day the exit cost is charged).
      - ``net_return = prod(1 + R_strat,i,k) - 1`` over ``[entry_t .. exit_t]``.
      - Open positions at the last bar are marked to market at the last close
        with ``exit_date=None``, ``exit_cost_date=None``, ``open=True``, and no exit cost.
    """
    dates = selected_prices.index
    n_prices = len(dates)
    records: list[dict[str, Any]] = []

    for asset in assets:
        price_arr = selected_prices[asset].to_numpy(dtype="float64")
        pos_arr = positions[asset].to_numpy(dtype="float64")
        strat_arr = asset_strategy_returns[asset].to_numpy(dtype="float64")  # len n_prices - 1

        in_trade = False
        entry_t = -1
        entry_price = 0.0
        compounded = 1.0

        for t in range(1, n_prices):
            prev_pos = pos_arr[t - 1]
            curr_pos = pos_arr[t]
            r_strat = strat_arr[t - 1]

            if not in_trade and prev_pos == 0.0 and curr_pos == 1.0:
                in_trade = True
                entry_t = t
                entry_price = float(price_arr[t - 1])
                compounded = 1.0 + float(r_strat)
            elif in_trade and curr_pos == 1.0:
                compounded *= 1.0 + float(r_strat)
            elif in_trade and curr_pos == 0.0:
                # Exit-cost day: include exit cost day return in net_return
                compounded *= 1.0 + float(r_strat)
                exit_price = float(price_arr[t - 1])
                gross_ret = exit_price / entry_price - 1.0
                net_ret = compounded - 1.0
                records.append(
                    {
                        "asset": asset,
                        "entry_date": dates[entry_t - 1],
                        "first_held_date": dates[entry_t],
                        "exit_date": dates[t - 1],
                        "exit_cost_date": dates[t],
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "gross_return": float(gross_ret),
                        "net_return": float(net_ret),
                        "bars_held": int(t - entry_t),
                        "open": False,
                    }
                )
                in_trade = False

        if in_trade:
            exit_price = float(price_arr[-1])
            gross_ret = exit_price / entry_price - 1.0
            net_ret = compounded - 1.0
            records.append(
                {
                    "asset": asset,
                    "entry_date": dates[entry_t - 1],
                    "first_held_date": dates[entry_t],
                    "exit_date": None,
                    "exit_cost_date": None,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "gross_return": float(gross_ret),
                    "net_return": float(net_ret),
                    "bars_held": int(n_prices - entry_t),
                    "open": True,
                }
            )

    if not records:
        return pd.DataFrame(columns=_TRADE_COLUMNS)
    return pd.DataFrame(records, columns=_TRADE_COLUMNS)


def _compute_trade_metrics(
    trades: pd.DataFrame,
    positions_ret_days: pd.DataFrame,
    turnover_matrix: pd.DataFrame,
    w: pd.Series,
    cost_rate: float,
    trading_days: int = config.TRADING_DAYS,
) -> dict[str, Any]:
    """Compute trade, exposure, turnover, and cost-drag metrics."""
    n_obs = len(positions_ret_days)
    if trades.empty:
        closed = trades
        n_open = 0
    else:
        closed = trades[~trades["open"]]
        n_open = int(trades["open"].sum())

    n_trades = int(len(closed))
    if n_trades == 0:
        win_rate = float("nan")
        profit_factor = float("nan")
    else:
        net_rets = closed["net_return"].to_numpy(dtype="float64")
        wins = net_rets[net_rets > 0.0]
        losses = net_rets[net_rets < 0.0]
        win_rate = float(len(wins) / n_trades)
        total_gains = float(wins.sum()) if len(wins) > 0 else 0.0
        total_losses = float(losses.sum()) if len(losses) > 0 else 0.0
        if total_losses == 0.0:
            profit_factor = float("nan")
        else:
            profit_factor = float(total_gains / abs(total_losses))

    weighted_pos = positions_ret_days.dot(w)
    exposure = float(weighted_pos.mean())

    daily_turnover = turnover_matrix.dot(w)
    total_turnover = float(daily_turnover.sum())
    annualised_turnover = float(total_turnover * (trading_days / n_obs))
    total_cost_drag = float(total_turnover * cost_rate)

    return {
        "n_trades": n_trades,
        "n_open_trades": n_open,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "exposure": exposure,
        "total_turnover": total_turnover,
        "annualised_turnover": annualised_turnover,
        "total_cost_drag": total_cost_drag,
    }


def buy_and_hold_benchmark(
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    cost_bps: float = config.TRANSACTION_COST_BPS,
    initial_capital: float = 10_000.0,
) -> tuple[pd.Series, pd.Series]:
    """Compute the Buy & Hold benchmark returns and equity curve with entry cost.

    Formula:
        $$R_{\\text{bh},p,t} = \\sum_i w_i \\left(R_{i,t} - c \\cdot \\mathbb{I}[t = \\text{first return day}]\\right)$$

    Entry cost ``c = cost_bps / 10000`` is charged **once** on the first return
    day; no exit cost is charged. Equity curve includes ``V0`` at ``prices.index[0]``.

    Args:
        prices: Cleaned strictly positive price DataFrame.
        weights: Long-only fractional weights (mapping or Series).
        cost_bps: One-way transaction cost in basis points (default 5 bps).
        initial_capital: Starting capital ``V0`` (default ``10_000.0``).

    Returns:
        Tuple of ``(benchmark_returns, benchmark_equity)``.
    """
    validate_prices_frame(prices)
    bps = _validate_cost_bps(cost_bps)
    v0 = _validate_capital(initial_capital)
    cost_rate = bps / 10_000.0

    weights_map, assets = normalize_weights_input(weights)
    w = validate_weights(weights_map, assets)
    missing_cols = [a for a in assets if a not in prices.columns]
    if missing_cols:
        raise ValueError(f"Weighted asset(s) missing from prices DataFrame: {missing_cols}.")

    selected = prices[assets].copy()
    if len(selected) < 2:
        raise ValueError(
            f"At least 2 price rows are required for benchmark; got {len(selected)}."
        )

    asset_ret = simple_returns(selected, drop_first=True)
    bh_asset_ret = asset_ret.copy()
    bh_asset_ret.iloc[0] = bh_asset_ret.iloc[0] - cost_rate

    bh_returns = bh_asset_ret.dot(w)
    bh_returns.name = "benchmark_return"

    bh_equity = equity_from_returns(bh_returns, v0=v0, start_label=selected.index[0])
    bh_equity.index = selected.index.copy()
    bh_equity.index.name = selected.index.name or "Date"
    bh_equity.name = "benchmark_equity"
    return bh_returns, bh_equity


def _run_backtest_with_positions(
    selected: pd.DataFrame,
    w: pd.Series,
    positions: pd.DataFrame,
    params: dict[str, Any],
    cost_bps: float,
    initial_capital: float,
    rf_annual: float,
) -> BacktestResult:
    """Core O(T * A) backtest executor accepting precomputed positions."""
    assets = list(w.index)
    cost_rate = cost_bps / 10_000.0

    asset_ret = simple_returns(selected, drop_first=True)
    pos_prev = positions.shift(1).fillna(0.0).iloc[1:]
    pos_curr = positions.iloc[1:]
    turnover = (pos_curr - pos_prev).abs()

    asset_strategy_ret = pos_curr * asset_ret - cost_rate * turnover
    asset_strategy_ret.columns = assets

    strategy_returns = asset_strategy_ret.dot(w)
    strategy_returns.name = "strategy_return"

    strategy_equity = equity_from_returns(
        strategy_returns, v0=initial_capital, start_label=selected.index[0]
    )
    strategy_equity.index = selected.index.copy()
    strategy_equity.index.name = selected.index.name or "Date"
    strategy_equity.name = "strategy_equity"

    benchmark_returns, benchmark_equity = buy_and_hold_benchmark(
        selected, w, cost_bps=cost_bps, initial_capital=initial_capital
    )

    trades = _extract_trades(selected, positions, asset_strategy_ret, assets)
    metrics = _compute_trade_metrics(
        trades=trades,
        positions_ret_days=pos_curr,
        turnover_matrix=turnover,
        w=w,
        cost_rate=cost_rate,
    )

    lag = params.get("execution_lag", 1)
    short_w = params.get("short_window", "custom")
    long_w = params.get("long_window", "custom")
    strat_label = f"SMA_{short_w}/{long_w}_lag{lag}"

    strat_report = build_risk_report_from_returns(
        strategy_returns, rf_annual=rf_annual, label=strat_label
    )
    bench_report = build_risk_report_from_returns(
        benchmark_returns, rf_annual=rf_annual, label="buy_and_hold_benchmark"
    )

    collected_warnings: list[str] = []
    for msg in strat_report.warnings:
        collected_warnings.append(f"[strategy] {msg}")
    for msg in bench_report.warnings:
        if msg not in strat_report.warnings:
            collected_warnings.append(f"[benchmark] {msg}")

    return BacktestResult(
        params=params,
        positions=positions.copy(),
        asset_strategy_returns=asset_strategy_ret,
        strategy_returns=strategy_returns,
        benchmark_returns=benchmark_returns,
        strategy_equity=strategy_equity,
        benchmark_equity=benchmark_equity,
        trades=trades,
        metrics=metrics,
        strategy_report=strat_report,
        benchmark_report=bench_report,
        warnings=collected_warnings,
    )


def run_backtest(
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    strategy: MovingAverageCrossover | None = None,
    cost_bps: float = config.TRANSACTION_COST_BPS,
    initial_capital: float = 10_000.0,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
) -> BacktestResult:
    """Run a per-asset vectorised backtest against a Buy & Hold benchmark.

    Follows ``docs/methodology.md`` Section 8 strictly (no look-ahead bias,
    additive one-way costs, daily restored target weights, equity curves
    including ``V0`` at the first price date).

    Args:
        prices: Cleaned strictly positive price DataFrame with at least
            ``strategy.long_window + 2`` rows.
        weights: Long-only fractional weights (mapping or Series).
        strategy: :class:`MovingAverageCrossover` instance (defaults to
            ``MovingAverageCrossover()`` = 20/50, lag 1).
        cost_bps: One-way transaction cost in basis points
            (defaults to ``config.TRANSACTION_COST_BPS`` = 5).
        initial_capital: Starting capital ``V0`` (default ``10_000.0``).
        rf_annual: Annual risk-free rate for RiskReport metrics
            (defaults to ``config.RISK_FREE_RATE_ANNUAL``).

    Returns:
        :class:`BacktestResult` containing returns, equity curves, trade log,
        summary metrics, Phase 3 risk reports, and warnings.

    Raises:
        ValueError: On invalid strategy, weights, cost, capital, NaN/non-positive
            prices, missing assets, or insufficient history.
    """
    validate_prices_frame(prices)
    strat = MovingAverageCrossover() if strategy is None else strategy
    if not isinstance(strat, MovingAverageCrossover):
        raise ValueError(
            "strategy must be a MovingAverageCrossover instance, "
            f"got {type(strat).__name__}."
        )

    bps = _validate_cost_bps(cost_bps)
    v0 = _validate_capital(initial_capital)

    weights_map, assets = normalize_weights_input(weights)
    w = validate_weights(weights_map, assets)

    missing_cols = [a for a in assets if a not in prices.columns]
    if missing_cols:
        raise ValueError(f"Weighted asset(s) missing from prices DataFrame: {missing_cols}.")

    selected = prices[assets].copy()
    min_rows = strat.long_window + 2
    if len(selected) < min_rows:
        raise ValueError(
            f"Insufficient price rows for long_window={strat.long_window}: "
            f"got {len(selected)}, require at least {min_rows} (long_window + 2)."
        )

    positions = strat.generate_positions(selected)
    params: dict[str, Any] = {
        "strategy": "MovingAverageCrossover",
        "short_window": strat.short_window,
        "long_window": strat.long_window,
        "execution_lag": strat.execution_lag,
        "cost_bps": bps,
        "initial_capital": v0,
        "rf_annual": float(rf_annual),
        "weights": w.to_dict(),
    }

    return _run_backtest_with_positions(
        selected=selected,
        w=w,
        positions=positions,
        params=params,
        cost_bps=bps,
        initial_capital=v0,
        rf_annual=rf_annual,
    )
