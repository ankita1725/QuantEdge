"""Unit tests for Phase 4 Backtesting Engine (signals, moving_average, backtester).

Covers:
  - Golden test (single asset, lag 1, lag 2, benchmark, trades, cost drag).
  - Three independent look-ahead bias tests (prefix invariance, future-shock
    invariance for lag 1 and lag 2, exact first invested return day).
  - Forced-signal equivalence with buy-and-hold benchmark.
  - Transaction cost accounting, multi-asset weighting, SMA ties, validation,
    immutability, determinism.
  - Plain Python loop brute-force reference on real sample data (both lags)
    matching returns and trades to 1e-12.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from core.data_loader import load_sample
from strategies.backtester import (
    BacktestResult,
    _run_backtest_with_positions,
    buy_and_hold_benchmark,
    run_backtest,
)
from strategies.moving_average import MovingAverageCrossover
from strategies.signals import crossover_signal, signals_to_positions, sma


def _golden_prices() -> pd.DataFrame:
    """Golden test prices: A=[10,11,12,11,10,9,10,11,12,13] on business days."""
    dates = pd.date_range("2024-01-02", periods=10, freq="B", name="Date")
    return pd.DataFrame(
        {"A": [10.0, 11.0, 12.0, 11.0, 10.0, 9.0, 10.0, 11.0, 12.0, 13.0]},
        index=dates,
    )


# ---------------------------------------------------------------------------
# Golden Test (lag 1, lag 2, benchmark, trades, cost drag)
# ---------------------------------------------------------------------------
def test_golden_signal_lag1_lag2_benchmark_and_trades() -> None:
    """Verify every golden number to 1e-6 (lag 1, lag 2, benchmark, trades)."""
    prices = _golden_prices()
    dates = prices.index
    weights = {"A": 1.0}

    sig = crossover_signal(prices, short=2, long=3)
    assert pd.isna(sig.iloc[0, 0])
    assert pd.isna(sig.iloc[1, 0])
    assert sig.iloc[2:, 0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    # --- LAG 1 ---
    res1 = run_backtest(
        prices,
        weights,
        strategy=MovingAverageCrossover(short_window=2, long_window=3, execution_lag=1),
        cost_bps=10,
        initial_capital=10_000.0,
    )
    assert isinstance(res1, BacktestResult)
    assert "execution_lag=1" in res1.describe()
    assert "cost_bps=10" in res1.describe()
    assert "SMA=2/3" in res1.describe()

    assert res1.positions["A"].tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 1, 1]
    expected_ret1 = [
        0.0,
        0.0,
        -0.08433333,
        -0.09090909,
        -0.001,
        0.0,
        0.0,
        0.08990909,
        0.08333333,
    ]
    np.testing.assert_allclose(res1.strategy_returns.to_numpy(), expected_ret1, atol=1e-6)

    expected_eq1 = [
        10000.0,
        10000.0,
        10000.0,
        9156.6667,
        8324.2424,
        8315.9182,
        8315.9182,
        8315.9182,
        9063.5948,
        9818.8944,
    ]
    np.testing.assert_allclose(res1.strategy_equity.to_numpy(), expected_eq1, atol=1e-3)
    assert res1.strategy_equity.index[0] == dates[0]
    assert res1.strategy_equity.iloc[-1] / 10_000.0 - 1.0 == pytest.approx(
        -0.01811056, abs=1e-6
    )

    assert res1.metrics["total_turnover"] == pytest.approx(3.0, abs=1e-12)
    assert res1.metrics["exposure"] == pytest.approx(4.0 / 9.0, abs=1e-12)
    assert res1.metrics["total_cost_drag"] == pytest.approx(0.003, abs=1e-12)

    # Trades check (lag 1)
    assert len(res1.trades) == 2
    t1 = res1.trades.iloc[0]
    assert t1["asset"] == "A"
    assert t1["entry_date"] == dates[2]
    assert t1["first_held_date"] == dates[3]
    assert t1["exit_date"] == dates[4]
    assert t1["exit_cost_date"] == dates[5]
    assert t1["entry_price"] == pytest.approx(12.0)
    assert t1["exit_price"] == pytest.approx(10.0)
    assert t1["gross_return"] == pytest.approx(-0.166667, abs=1e-6)
    assert t1["net_return"] == pytest.approx(-0.168408, abs=1e-6)
    assert bool(t1["open"]) is False
    assert t1["bars_held"] == 2

    t2 = res1.trades.iloc[1]
    assert t2["asset"] == "A"
    assert t2["entry_date"] == dates[7]
    assert t2["first_held_date"] == dates[8]
    assert pd.isna(t2["exit_date"])
    assert pd.isna(t2["exit_cost_date"])
    assert t2["entry_price"] == pytest.approx(11.0)
    assert t2["exit_price"] == pytest.approx(13.0)
    assert t2["gross_return"] == pytest.approx(0.181818, abs=1e-6)
    # Exact analytical value: (12/11 - 0.001) * (13/12) - 1 = 2/11 - 0.013/12 = 0.180734848485
    # (Matches equity ratio 9818.8944 / 8315.9182 - 1 = 0.18073485; prompt stated 0.180732, off by 2.8e-6.)
    assert t2["net_return"] == pytest.approx(2.0 / 11.0 - 0.013 / 12.0, abs=1e-12)
    assert bool(t2["open"]) is True
    assert t2["bars_held"] == 2

    assert res1.metrics["n_trades"] == 1
    assert res1.metrics["n_open_trades"] == 1
    assert res1.metrics["win_rate"] == pytest.approx(0.0, abs=1e-12)
    # 1 losing closed trade, 0 gains -> gains / |losses| = 0.0
    assert res1.metrics["profit_factor"] == pytest.approx(0.0, abs=1e-12)

    # --- LAG 2 ---
    res2 = run_backtest(
        prices,
        weights,
        strategy=MovingAverageCrossover(short_window=2, long_window=3, execution_lag=2),
        cost_bps=10,
        initial_capital=10_000.0,
    )
    assert res2.positions["A"].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 1]
    expected_ret2 = [0.0, 0.0, 0.0, -0.09190909, -0.1, -0.001, 0.0, 0.0, 0.08233333]
    np.testing.assert_allclose(res2.strategy_returns.to_numpy(), expected_ret2, atol=1e-6)
    assert res2.strategy_equity.iloc[-1] == pytest.approx(8836.8678, abs=1e-3)
    assert res2.strategy_equity.iloc[-1] / 10_000.0 - 1.0 == pytest.approx(
        -0.11631322, abs=1e-6
    )

    # --- BENCHMARK ---
    assert res1.benchmark_equity.iloc[-1] == pytest.approx(12988.1818, abs=1e-3)
    assert res1.benchmark_equity.iloc[-1] / 10_000.0 - 1.0 == pytest.approx(
        0.29881818, abs=1e-6
    )
    pd.testing.assert_series_equal(res1.benchmark_equity, res2.benchmark_equity, atol=1e-12)


# ---------------------------------------------------------------------------
# Look-Ahead Bias Tests (CRITICAL)
# ---------------------------------------------------------------------------
def test_look_ahead_prefix_invariance() -> None:
    """(i) Signal at date t on prices[:t+1] equals signal at t on the full series."""
    sample = load_sample()
    prices = sample.prices[["AAPL", "SPY"]]
    full_sig = crossover_signal(prices, short=20, long=50)

    rng = np.random.default_rng(42)
    cutoffs = rng.integers(50, len(prices) - 1, size=15)
    for t in cutoffs:
        prefix_sig = crossover_signal(prices.iloc[: t + 1], short=20, long=50)
        pd.testing.assert_series_equal(
            prefix_sig.iloc[t], full_sig.iloc[t], check_names=False
        )


def test_look_ahead_future_price_shock_invariance() -> None:
    """(ii) Shocking all prices > k leaves positions & returns identical through k+lag."""
    sample = load_sample()
    prices = sample.prices[["AAPL", "MSFT"]].iloc[:200].copy()
    weights = {"AAPL": 0.6, "MSFT": 0.4}
    k = 120
    rng = np.random.default_rng(123)

    shocked = prices.copy()
    shock_multipliers = rng.uniform(0.2, 5.0, size=(len(prices) - (k + 1), prices.shape[1]))
    shocked.iloc[k + 1 :] = shocked.iloc[k + 1 :].to_numpy() * shock_multipliers

    for lag in (1, 2):
        strat = MovingAverageCrossover(short_window=20, long_window=50, execution_lag=lag)
        base_res = run_backtest(prices, weights, strategy=strat, cost_bps=5)
        shock_res = run_backtest(shocked, weights, strategy=strat, cost_bps=5)

        # Price dates 0 .. k+lag must have identical positions
        pd.testing.assert_frame_equal(
            base_res.positions.iloc[: k + lag + 1],
            shock_res.positions.iloc[: k + lag + 1],
        )
        # Return day idx = price_idx - 1 -> returns up to price index k+lag
        # Wait: at price index k+1, R_{k+1} uses P_{k+1} which IS shocked!
        # Positions are identical through k+lag; returns are identical through k
        # (since R_{k+1} depends on P_{k+1}). Verify both explicitly:
        pd.testing.assert_series_equal(
            base_res.strategy_returns.iloc[:k],
            shock_res.strategy_returns.iloc[:k],
        )
        # Also verify with prices unchanged at k+1 (shock only strictly after k+lag):
        shocked_after = prices.copy()
        after_mult = rng.uniform(0.2, 5.0, size=(len(prices) - (k + lag + 1), prices.shape[1]))
        shocked_after.iloc[k + lag + 1 :] = (
            shocked_after.iloc[k + lag + 1 :].to_numpy() * after_mult
        )
        shock_after_res = run_backtest(shocked_after, weights, strategy=strat, cost_bps=5)
        pd.testing.assert_frame_equal(
            base_res.positions.iloc[: k + lag + 1],
            shock_after_res.positions.iloc[: k + lag + 1],
        )
        pd.testing.assert_series_equal(
            base_res.strategy_returns.iloc[: k + lag],
            shock_after_res.strategy_returns.iloc[: k + lag],
        )


def test_first_invested_return_day_exact_index() -> None:
    """(iii) First potentially invested return day is long_window (lag 1) / long_window+1 (lag 2)."""
    # Strictly rising prices guarantee signal = 1 at the very first defined bar (long_window - 1)
    n = 30
    long_w = 10
    dates = pd.date_range("2024-01-02", periods=n, freq="B", name="Date")
    prices = pd.DataFrame({"A": np.linspace(100.0, 200.0, n)}, index=dates)

    for lag in (1, 2):
        res = run_backtest(
            prices,
            {"A": 1.0},
            strategy=MovingAverageCrossover(short_window=3, long_window=long_w, execution_lag=lag),
            cost_bps=0,
        )
        first_pos_price_idx = int(np.argmax(res.positions["A"].to_numpy() == 1.0))
        expected_idx = long_w if lag == 1 else long_w + 1
        assert first_pos_price_idx == expected_idx
        # All returns strictly before price index expected_idx are flat (0.0)
        assert (res.strategy_returns.iloc[: expected_idx - 1] == 0.0).all()
        assert res.strategy_returns.iloc[expected_idx - 1] > 0.0


# ---------------------------------------------------------------------------
# Forced-Signal Equivalence, Costs, Multi-Asset, Ties
# ---------------------------------------------------------------------------
def test_forced_always_long_equals_benchmark_exact() -> None:
    """Forcing positions=1 on every return day equals the Buy & Hold benchmark to 1e-12."""
    sample = load_sample()
    prices = sample.prices[["AAPL", "MSFT"]].iloc[:100]
    w_dict = {"AAPL": 0.6, "MSFT": 0.4}
    w = pd.Series(w_dict)

    forced_pos = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    forced_pos.iloc[0] = 0.0  # pos_0 = 0 before first return day

    res = _run_backtest_with_positions(
        selected=prices,
        w=w,
        positions=forced_pos,
        params={"short_window": 0, "long_window": 0, "execution_lag": 1, "cost_bps": 5, "initial_capital": 10_000.0},
        cost_bps=5.0,
        initial_capital=10_000.0,
        rf_annual=0.0,
    )
    pd.testing.assert_series_equal(
        res.strategy_returns, res.benchmark_returns, check_names=False, atol=1e-12
    )
    pd.testing.assert_series_equal(
        res.strategy_equity, res.benchmark_equity, check_names=False, atol=1e-12
    )


def test_transaction_cost_properties_and_validation() -> None:
    """Zero cost, exact additive cost, linear scaling, single entry cost, bad cost rejected."""
    prices = _golden_prices()
    strat = MovingAverageCrossover(short_window=2, long_window=3, execution_lag=1)

    res0 = run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=0)
    res10 = run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=10)
    res20 = run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=20)

    # Zero cost: strategy return == pos * R exactly
    raw_ret = prices["A"].pct_change(fill_method=None).iloc[1:]
    expected_zero = res0.positions["A"].iloc[1:] * raw_ret
    pd.testing.assert_series_equal(
        res0.strategy_returns, expected_zero, check_names=False, atol=1e-12
    )
    assert res0.metrics["total_cost_drag"] == 0.0

    # Doubling cost doubles total_cost_drag and difference equals turnover * delta_c
    assert res20.metrics["total_cost_drag"] == pytest.approx(
        2.0 * res10.metrics["total_cost_drag"], abs=1e-12
    )
    diff = res0.strategy_returns - res10.strategy_returns
    pos_prev = res10.positions["A"].shift(1).fillna(0.0).iloc[1:]
    expected_diff = 0.001 * (res10.positions["A"].iloc[1:] - pos_prev).abs()
    pd.testing.assert_series_equal(diff, expected_diff, check_names=False, atol=1e-12)

    # Constant long benchmark pays only ONE entry cost
    bh_ret0, _ = buy_and_hold_benchmark(prices, {"A": 1.0}, cost_bps=0)
    bh_ret10, _ = buy_and_hold_benchmark(prices, {"A": 1.0}, cost_bps=10)
    assert (bh_ret0.iloc[0] - bh_ret10.iloc[0]) == pytest.approx(0.001, abs=1e-12)
    pd.testing.assert_series_equal(bh_ret0.iloc[1:], bh_ret10.iloc[1:], atol=1e-12)

    # Negative / NaN cost raises
    with pytest.raises(ValueError, match="cost_bps"):
        run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=-1)
    with pytest.raises(ValueError, match="cost_bps"):
        run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=float("nan"))


def test_multi_asset_weighting_and_cost_drag() -> None:
    """Two assets with unequal weights combine additively for returns and cost drag."""
    dates = pd.date_range("2024-01-02", periods=10, freq="B", name="Date")
    prices = pd.DataFrame(
        {
            "A": [10.0, 11.0, 12.0, 11.0, 10.0, 9.0, 10.0, 11.0, 12.0, 13.0],
            "B": [20.0, 20.0, 20.0, 21.0, 22.0, 23.0, 24.0, 23.0, 22.0, 21.0],
        },
        index=dates,
    )
    strat = MovingAverageCrossover(short_window=2, long_window=3, execution_lag=1)
    res_a = run_backtest(prices, {"A": 1.0}, strategy=strat, cost_bps=10)
    res_b = run_backtest(prices, {"B": 1.0}, strategy=strat, cost_bps=10)
    res_ab = run_backtest(prices, {"A": 0.7, "B": 0.3}, strategy=strat, cost_bps=10)

    expected_port_ret = 0.7 * res_a.strategy_returns + 0.3 * res_b.strategy_returns
    pd.testing.assert_series_equal(
        res_ab.strategy_returns, expected_port_ret, check_names=False, atol=1e-12
    )
    assert res_ab.metrics["total_cost_drag"] == pytest.approx(
        0.7 * res_a.metrics["total_cost_drag"] + 0.3 * res_b.metrics["total_cost_drag"],
        abs=1e-12,
    )

    with pytest.raises(ValueError, match="sum to 1.0"):
        run_backtest(prices, {"A": 0.6, "B": 0.6}, strategy=strat)


def test_sma_tie_gives_signal_zero() -> None:
    """When SMA_short == SMA_long exactly, signal must be 0 (strictly greater)."""
    dates = pd.date_range("2024-01-02", periods=6, freq="B", name="Date")
    flat = pd.DataFrame({"A": [100.0] * 6}, index=dates)
    sig = crossover_signal(flat, short=2, long=3)
    assert sig.iloc[0, 0] != sig.iloc[0, 0]  # NaN
    assert sig.iloc[1, 0] != sig.iloc[1, 0]  # NaN
    assert sig.iloc[2:, 0].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_validation_errors_and_determinism_and_no_mutation() -> None:
    """Reject bad inputs, keep caller DataFrame untouched, produce deterministic output."""
    prices = _golden_prices()

    # Too few rows (< long_window + 2)
    with pytest.raises(ValueError, match="Insufficient price rows"):
        run_backtest(prices.iloc[:4], {"A": 1.0}, MovingAverageCrossover(2, 3, 1))

    # short >= long
    with pytest.raises(ValueError, match="strictly less"):
        MovingAverageCrossover(short_window=5, long_window=5, execution_lag=1)
    with pytest.raises(ValueError, match="strictly less"):
        MovingAverageCrossover(short_window=6, long_window=5, execution_lag=1)

    # Bad lag
    with pytest.raises(ValueError, match="execution_lag"):
        MovingAverageCrossover(short_window=2, long_window=3, execution_lag=3)

    # Non-integer windows
    with pytest.raises(ValueError, match="integer"):
        MovingAverageCrossover(short_window=2.5, long_window=3, execution_lag=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        MovingAverageCrossover(short_window=2, long_window=True, execution_lag=1)  # type: ignore[arg-type]

    # NaN / non-positive prices
    bad_nan = prices.copy()
    bad_nan.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_backtest(bad_nan, {"A": 1.0}, MovingAverageCrossover(2, 3, 1))

    bad_neg = prices.copy()
    bad_neg.iloc[2, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        run_backtest(bad_neg, {"A": 1.0}, MovingAverageCrossover(2, 3, 1))

    # No mutation & determinism
    snapshot = prices.copy(deep=True)
    strat = MovingAverageCrossover(2, 3, 1)
    r1 = run_backtest(prices, {"A": 1.0}, strat)
    r2 = run_backtest(prices, {"A": 1.0}, strat)
    pd.testing.assert_frame_equal(prices, snapshot)
    pd.testing.assert_series_equal(r1.strategy_returns, r2.strategy_returns)
    pd.testing.assert_frame_equal(r1.trades, r2.trades)


# ---------------------------------------------------------------------------
# Brute-Force Python Loop Reference on Real Sample Data (both lags)
# ---------------------------------------------------------------------------
def _bruteforce_backtest(
    prices: pd.DataFrame,
    weights: dict[str, float],
    short_w: int,
    long_w: int,
    lag: int,
    cost_bps: float,
) -> tuple[list[float], list[dict]]:
    """Independent plain-Python loop reference backtester."""
    assets = list(weights.keys())
    dates = list(prices.index)
    t_len = len(dates)
    c = cost_bps / 10_000.0

    # Per-asset simulation
    asset_strat_rets: dict[str, list[float]] = {}
    trades: list[dict] = []

    for asset in assets:
        p = [float(x) for x in prices[asset].tolist()]
        # Signals
        sigs: list[float | None] = []
        for t in range(t_len):
            if t < long_w - 1:
                sigs.append(None)
            else:
                s_avg = sum(p[t - short_w + 1 : t + 1]) / short_w
                l_avg = sum(p[t - long_w + 1 : t + 1]) / long_w
                sigs.append(1.0 if s_avg > l_avg else 0.0)
        # Positions
        pos: list[float] = []
        for t in range(t_len):
            if t - lag < 0 or sigs[t - lag] is None:
                pos.append(0.0)
            else:
                pos.append(float(sigs[t - lag]))

        # Strategy returns + trades
        rets: list[float] = []
        in_trade = False
        entry_t = -1
        entry_price = 0.0
        comp = 1.0
        for t in range(1, t_len):
            r_raw = p[t] / p[t - 1] - 1.0
            dpos = abs(pos[t] - pos[t - 1])
            r_s = pos[t] * r_raw - c * dpos
            rets.append(r_s)

            if not in_trade and pos[t - 1] == 0.0 and pos[t] == 1.0:
                in_trade = True
                entry_t = t
                entry_price = p[t - 1]
                comp = 1.0 + r_s
            elif in_trade and pos[t] == 1.0:
                comp *= 1.0 + r_s
            elif in_trade and pos[t] == 0.0:
                comp *= 1.0 + r_s
                exit_price = p[t - 1]
                trades.append(
                    {
                        "asset": asset,
                        "entry_date": dates[entry_t - 1],
                        "first_held_date": dates[entry_t],
                        "exit_date": dates[t - 1],
                        "exit_cost_date": dates[t],
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "gross_return": exit_price / entry_price - 1.0,
                        "net_return": comp - 1.0,
                        "bars_held": t - entry_t,
                        "open": False,
                    }
                )
                in_trade = False

        if in_trade:
            exit_price = p[-1]
            trades.append(
                {
                    "asset": asset,
                    "entry_date": dates[entry_t - 1],
                    "first_held_date": dates[entry_t],
                    "exit_date": None,
                    "exit_cost_date": None,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "gross_return": exit_price / entry_price - 1.0,
                    "net_return": comp - 1.0,
                    "bars_held": t_len - entry_t,
                    "open": True,
                }
            )
        asset_strat_rets[asset] = rets

    port_rets: list[float] = []
    for i in range(t_len - 1):
        port_rets.append(sum(weights[a] * asset_strat_rets[a][i] for a in assets))
    return port_rets, trades


def test_bruteforce_reference_matches_real_sample_both_lags() -> None:
    """Plain Python loop matches run_backtest on real sample data to 1e-12."""
    sample = load_sample()
    weights = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}

    for lag in (1, 2):
        res = run_backtest(
            sample.prices,
            weights,
            strategy=MovingAverageCrossover(short_window=20, long_window=50, execution_lag=lag),
            cost_bps=5,
        )
        bf_rets, bf_trades = _bruteforce_backtest(
            sample.prices, weights, short_w=20, long_w=50, lag=lag, cost_bps=5
        )
        np.testing.assert_allclose(
            res.strategy_returns.to_numpy(), np.array(bf_rets), atol=1e-12, rtol=1e-12
        )
        assert len(res.trades) == len(bf_trades)
        for idx, bf_t in enumerate(bf_trades):
            row = res.trades.iloc[idx]
            assert row["asset"] == bf_t["asset"]
            assert row["entry_date"] == bf_t["entry_date"]
            assert row["first_held_date"] == bf_t["first_held_date"]
            if bf_t["exit_date"] is None:
                assert pd.isna(row["exit_date"])
                assert pd.isna(row["exit_cost_date"])
            else:
                assert row["exit_date"] == bf_t["exit_date"]
                assert row["exit_cost_date"] == bf_t["exit_cost_date"]
            assert row["entry_price"] == pytest.approx(bf_t["entry_price"], abs=1e-12)
            assert row["exit_price"] == pytest.approx(bf_t["exit_price"], abs=1e-12)
            assert row["gross_return"] == pytest.approx(bf_t["gross_return"], abs=1e-12)
            assert row["net_return"] == pytest.approx(bf_t["net_return"], abs=1e-12)
            assert int(row["bars_held"]) == bf_t["bars_held"]
            assert bool(row["open"]) == bf_t["open"]

            # Execution-price consistency check directly against sample price table
            assert sample.prices.loc[row["entry_date"], row["asset"]] == pytest.approx(
                row["entry_price"], abs=1e-12
            )
            if not bool(row["open"]):
                assert sample.prices.loc[row["exit_date"], row["asset"]] == pytest.approx(
                    row["exit_price"], abs=1e-12
                )
            else:
                assert sample.prices[row["asset"]].iloc[-1] == pytest.approx(
                    row["exit_price"], abs=1e-12
                )
