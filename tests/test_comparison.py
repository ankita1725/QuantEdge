"""Unit tests for Phase 8 strategy comparison (strategies.comparison)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from strategies.backtester import run_backtest
from strategies.comparison import ComparisonResult, TABLE_COLUMNS, compare_strategies, presets
from strategies.moving_average import MovingAverageCrossover as MA
from visualization.dashboard import comparison_display_table

W = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    c, _ = clean_prices(load_sample().prices)
    return c


@pytest.fixture(scope="module")
def cmp_(clean) -> ComparisonResult:
    return compare_strategies(clean, W, rf_annual=0.04, cost_bps=7.5, initial_capital=25_000)


def test_each_row_equals_a_standalone_backtest(clean, cmp_) -> None:
    for name, (s, l, lag) in config.COMPARISON_PRESETS.items():
        solo = run_backtest(clean, W, MA(s, l, lag), 7.5, 25_000, 0.04)
        pd.testing.assert_series_equal(cmp_.results[name].strategy_equity, solo.strategy_equity)
        row = cmp_.table.loc[name]
        assert row["sharpe"] == solo.strategy_report.sharpe
        assert row["cagr"] == solo.strategy_report.cagr
        assert row["max_drawdown"] == solo.strategy_report.max_drawdown
        assert row["final_value"] == float(solo.strategy_equity.iloc[-1])
        assert row["n_trades"] == solo.metrics["n_trades"]
        assert row["total_cost_drag"] == solo.metrics["total_cost_drag"]
        pd.testing.assert_series_equal(cmp_.equity[name], solo.strategy_equity, check_names=False)


def test_benchmark_row_is_shared_and_identical_across_runs(clean, cmp_) -> None:
    benches = [r.benchmark_equity for r in cmp_.results.values()]
    for b in benches[1:]:
        pd.testing.assert_series_equal(benches[0], b)
    row = cmp_.table.loc[config.BENCHMARK_LABEL]
    assert row["final_value"] == float(benches[0].iloc[-1])
    assert row["exposure"] == 1.0
    assert row[["n_trades", "win_rate", "total_cost_drag", "annualised_turnover"]].isna().all()
    assert list(cmp_.equity.columns)[-1] == config.BENCHMARK_LABEL
    pd.testing.assert_index_equal(cmp_.equity.index, benches[0].index)
    assert not cmp_.equity.isna().any().any()


def test_shared_parameters_are_recorded(cmp_) -> None:
    assert cmp_.params["cost_bps"] == 7.5 and cmp_.params["initial_capital"] == 25_000.0 and cmp_.params["rf_annual"] == 0.04
    assert cmp_.params["strategies"]["SMA 50/200, lag 2"] == {"short_window": 50, "long_window": 200, "execution_lag": 2}
    assert all(float(e.iloc[0]) == 25_000.0 for _, e in cmp_.equity.items())
    assert tuple(cmp_.table.columns) == TABLE_COLUMNS


def test_order_is_preserved_and_nothing_is_ranked(clean) -> None:
    a = compare_strategies(clean, W, {"z first": MA(20, 50, 1), "a second": MA(10, 30, 1)})
    assert list(a.table.index) == ["z first", "a second", config.BENCHMARK_LABEL]
    assert list(comparison_display_table(a)["Strategy"]) == ["z first", "a second", config.BENCHMARK_LABEL]
    assert not hasattr(a, "best") and not hasattr(a, "ranking")


def test_multiple_comparison_warning_only_for_more_than_one(clean, cmp_) -> None:
    assert any("selection bias" in w for w in cmp_.warnings)
    one = compare_strategies(clean, W, {"only": MA(20, 50, 1)})
    assert not any("selection bias" in w for w in one.warnings)
    assert "not ranked" in one.disclaimer and "past performance" in one.disclaimer


def test_inputs_not_mutated(clean) -> None:
    before, w = clean.copy(deep=True), dict(W)
    compare_strategies(clean, w)
    pd.testing.assert_frame_equal(clean, before)
    assert w == W


def test_presets_helper() -> None:
    assert list(presets()) == list(config.COMPARISON_PRESETS)
    assert presets(["SMA 20/50, lag 2"])["SMA 20/50, lag 2"] == MA(20, 50, 2)
    with pytest.raises(ValueError, match="Unknown preset"):
        presets(["SMA 1/2"])


@pytest.mark.parametrize(
    "strategies, match",
    [
        ({}, "non-empty"),
        ([MA()], "non-empty"),
        ({"": MA()}, "non-empty strings"),
        ({"  ": MA()}, "non-empty strings"),
        ({1: MA()}, "non-empty strings"),
        ({config.BENCHMARK_LABEL: MA()}, "reserved"),
        ({"a": (20, 50)}, "MovingAverageCrossover"),
        ({"a": MA(20, 50, 1), "b": MA(20, 50, 1)}, "identical settings"),
        ({"a": MA(20, 50, 1), " a ": MA(10, 30, 1)}, "Duplicate strategy name"),
        ({f"s{i}": MA(5, 10 + i, 1) for i in range(config.MAX_COMPARED_STRATEGIES + 1)}, "At most"),
    ],
)
def test_invalid_strategies_rejected(clean, strategies, match) -> None:
    with pytest.raises(ValueError, match=match):
        compare_strategies(clean, W, strategies)


def test_backtest_errors_name_the_failing_strategy(clean) -> None:
    short_history = clean.iloc[:100]
    with pytest.raises(ValueError, match=r"Strategy 'long one': .*Insufficient"):
        compare_strategies(short_history, W, {"fine": MA(20, 50, 1), "long one": MA(50, 200, 1)})
    with pytest.raises(ValueError, match="sum"):
        compare_strategies(clean, {"AAPL": 0.5, "MSFT": 0.6})  # weights are never renormalised
    with pytest.raises(ValueError, match="cost"):
        compare_strategies(clean, W, cost_bps=-1)


def test_max_strategies_fit_the_chart_palette(clean) -> None:
    many = {f"s{i}": MA(5, 10 + i, 1) for i in range(config.MAX_COMPARED_STRATEGIES)}
    res = compare_strategies(clean, W, many)
    assert res.equity.shape[1] == config.MAX_COMPARED_STRATEGIES + 1 == len(config.CHART_COLORS)
    from visualization.charts import equity_curve_chart
    equity_curve_chart({c: res.equity[c] for c in res.equity.columns})  # must not raise


def test_display_table_formats_and_marks_benchmark_gaps(cmp_) -> None:
    t = comparison_display_table(cmp_)
    assert len(t) == len(cmp_.table)
    bench = t.iloc[-1]
    assert bench["Strategy"] == config.BENCHMARK_LABEL
    assert bench["Closed trades"] == "n/a" and bench["Win rate"] == "n/a" and bench["Cost drag"] == "n/a"
    assert bench["Time invested"] == "100%"
    assert t.iloc[0]["Closed trades"] == str(int(cmp_.table.iloc[0]["n_trades"]))
    assert all(t[c].map(lambda v: isinstance(v, str)).all() for c in t.columns)
    with pytest.raises(ValueError, match="ComparisonResult"):
        comparison_display_table(object())  # type: ignore[arg-type]
