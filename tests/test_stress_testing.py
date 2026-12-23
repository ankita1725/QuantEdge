"""Unit tests for Phase 6 stress testing (risk.stress_testing).

Covers golden values, brute-force plain-Python references, fuzzing, validation errors,
immutability, warning hygiene and the mandatory disclaimer.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from core.returns import simple_returns
from portfolio.portfolio_manager import compute_portfolio
from risk.stress_testing import (
    DISCLAIMER,
    StressTestResult,
    estimate_betas,
    run_stress_tests,
    run_stress_tests_for_portfolio,
    run_stress_tests_from_prices,
    stressed_returns,
)

REAL_WEIGHTS = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


def _dates(n: int, start: str = "2021-01-04") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _synthetic(n: int = 300, seed: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    """Market m and assets with exactly known betas: A=2m, B=0.5m+0.001, C=-0.5m."""
    rng = np.random.default_rng(seed)
    idx = _dates(n)
    m = pd.Series(rng.normal(0.0004, 0.01, n), index=idx, name="MKT")
    assets = pd.DataFrame({"A": 2.0 * m, "B": 0.5 * m + 0.001, "C": -0.5 * m + 0.0005}, index=idx)
    return assets, m


@pytest.fixture(scope="module")
def real_prices() -> pd.DataFrame:
    clean, _ = clean_prices(load_sample().prices)
    return clean


# ---------------------------------------------------------------------------
# Betas
# ---------------------------------------------------------------------------
def test_betas_exact_for_constructed_assets() -> None:
    assets, m = _synthetic()
    tbl = estimate_betas(assets, m)
    assert tbl.loc["A", "beta"] == pytest.approx(2.0, abs=1e-12)
    assert tbl.loc["B", "beta"] == pytest.approx(0.5, abs=1e-12)
    assert tbl.loc["C", "beta"] == pytest.approx(-0.5, abs=1e-12)
    assert np.allclose(tbl["r_squared"].to_numpy(), 1.0, atol=1e-12)
    assert (tbl["n_obs"] == len(m)).all()


def test_beta_of_market_on_itself_is_one_and_matches_polyfit() -> None:
    assets, m = _synthetic(seed=7)
    noisy = assets.copy()
    noisy["N"] = 1.3 * m + np.random.default_rng(9).normal(0, 0.01, len(m))
    noisy["MKT"] = m
    tbl = estimate_betas(noisy, m)
    assert tbl.loc["MKT", "beta"] == pytest.approx(1.0, abs=1e-12)
    slope = np.polyfit(m.to_numpy(), noisy["N"].to_numpy(), 1)[0]
    assert tbl.loc["N", "beta"] == pytest.approx(slope, abs=1e-12)
    corr = np.corrcoef(m.to_numpy(), noisy["N"].to_numpy())[0, 1]
    assert tbl.loc["N", "r_squared"] == pytest.approx(corr**2, abs=1e-12)


def test_portfolio_beta_equals_regression_of_portfolio_returns() -> None:
    assets, m = _synthetic(seed=3)
    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    res = run_stress_tests(assets, w, m)
    port = assets.dot(pd.Series(w))
    slope = np.polyfit(m.to_numpy(), port.to_numpy(), 1)[0]
    assert res.portfolio_beta == pytest.approx(slope, abs=1e-12)
    assert res.portfolio_beta == pytest.approx(0.5 * 2.0 + 0.3 * 0.5 + 0.2 * -0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# Market shock
# ---------------------------------------------------------------------------
def test_market_shock_golden_values_and_contributions() -> None:
    assets, m = _synthetic()
    res = run_stress_tests(assets[["A", "B"]], {"A": 0.5, "B": 0.5}, m, market_shocks=(-0.2, 0.1))
    # beta_p = 0.5*2 + 0.5*0.5 = 1.25
    row = res.market_shocks.loc[-0.2]
    assert row["portfolio_return"] == pytest.approx(-0.25, abs=1e-12)
    assert row["value_change"] == pytest.approx(-2500.0, abs=1e-9)
    assert row["ending_value"] == pytest.approx(7500.0, abs=1e-9)
    assert not row["floor_binding"]
    contrib = res.market_shock_contributions.loc[-0.2]
    assert contrib["A"] == pytest.approx(-0.20, abs=1e-12)
    assert contrib["B"] == pytest.approx(-0.05, abs=1e-12)
    assert res.market_shocks.loc[0.1, "portfolio_return"] == pytest.approx(0.125, abs=1e-12)


def test_market_shock_floors_asset_at_minus_100_percent() -> None:
    rng = np.random.default_rng(5)
    idx = _dates(200)
    m = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    assets = pd.DataFrame({"H": 4.0 * m, "Z": 0.0 * m + rng.normal(0, 0.001, 200)}, index=idx)
    beta_z = estimate_betas(assets, m).loc["Z", "beta"]
    res = run_stress_tests(assets, {"H": 0.5, "Z": 0.5}, m, market_shocks=(-0.4,), scenarios={})
    row = res.market_shocks.loc[-0.4]
    assert row["floor_binding"]
    assert row["portfolio_return"] == pytest.approx(0.5 * -1.0 + 0.5 * beta_z * -0.4, abs=1e-12)
    assert any("floor" in w for w in res.warnings)


def test_market_shock_fuzz_matches_brute_force() -> None:
    rng = np.random.default_rng(11)
    for trial in range(40):
        n_assets = int(rng.integers(2, 6))
        n = int(rng.integers(80, 400))
        idx = _dates(n)
        m = pd.Series(rng.normal(0.0003, rng.uniform(0.005, 0.02), n), index=idx)
        betas_true = rng.uniform(-1.0, 3.0, n_assets)
        cols = {f"X{i}": betas_true[i] * m + rng.normal(0, 0.01, n) for i in range(n_assets)}
        assets = pd.DataFrame(cols, index=idx)
        raw = rng.uniform(0.0, 1.0, n_assets)
        w = {c: float(v / raw.sum()) for c, v in zip(assets.columns, raw)}
        w[assets.columns[-1]] = 1.0 - sum(v for k, v in w.items() if k != assets.columns[-1])
        shocks = tuple(sorted(rng.uniform(-0.6, 0.3, 3)))
        res = run_stress_tests(assets, w, m, market_shocks=shocks, scenarios={}, horizons=(1,))
        mv, mm = m.to_numpy(), m.to_numpy().mean()
        for s in shocks:
            expected = 0.0
            for c in assets.columns:
                y = assets[c].to_numpy()
                beta = sum((a - mm) * (b - y.mean()) for a, b in zip(mv, y)) / sum((a - mm) ** 2 for a in mv)
                expected += w[c] * max(beta * s, -1.0)
            assert res.market_shocks.loc[s, "portfolio_return"] == pytest.approx(expected, abs=1e-10)
            assert res.market_shock_contributions.loc[s].sum() == pytest.approx(
                res.market_shocks.loc[s, "portfolio_return"], abs=1e-12
            )


# ---------------------------------------------------------------------------
# Volatility shock
# ---------------------------------------------------------------------------
def test_stressed_returns_scale_std_by_k_and_preserve_mean() -> None:
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.001, 0.01, 500), index=_dates(500))
    for k in (0.5, 1.0, 1.5, 2.0, 3.0):
        s, binding = stressed_returns(r, k)
        assert not binding
        assert s.std(ddof=1) == pytest.approx(k * r.std(ddof=1), rel=1e-12)
        assert s.mean() == pytest.approx(r.mean(), abs=1e-14)
    s1, _ = stressed_returns(r, 1.0)
    assert np.allclose(s1.to_numpy(), r.to_numpy(), atol=1e-15)


def test_vol_shock_var_cvar_closed_form() -> None:
    rng = np.random.default_rng(4)
    idx = _dates(400)
    assets = pd.DataFrame({"A": rng.normal(0.0008, 0.012, 400)}, index=idx)
    m = pd.Series(rng.normal(0.0, 0.01, 400), index=idx)
    res = run_stress_tests(assets, {"A": 1.0}, m, vol_multipliers=(2.0,), scenarios={})
    r = assets["A"].to_numpy()
    mu = r.mean()
    q = np.quantile(r, 0.05, method="linear")
    tail_mean = r[r <= q].mean()
    base = res.vol_shocks.loc[1.0]
    assert base["var"] == pytest.approx(-q, abs=1e-12)
    assert base["cvar"] == pytest.approx(-tail_mean, abs=1e-12)
    k = 2.0
    assert res.vol_shocks.loc[k, "var"] == pytest.approx(-(mu + k * (q - mu)), abs=1e-12)
    assert res.vol_shocks.loc[k, "cvar"] == pytest.approx(-(mu + k * (tail_mean - mu)), abs=1e-12)
    assert res.vol_shocks.loc[k, "annualised_volatility"] == pytest.approx(
        k * r.std(ddof=1) * math.sqrt(252), rel=1e-12
    )
    assert list(res.vol_shocks.index) == [1.0, 2.0]


def test_vol_shock_floor_flagged_and_reported() -> None:
    r = pd.Series([0.001] * 60 + [-0.30] + [0.001] * 60, index=_dates(121))
    s, binding = stressed_returns(r, 4.0)
    assert binding
    assert s.min() == -1.0
    idx = r.index
    assets = pd.DataFrame({"A": r}, index=idx)
    m = pd.Series(np.random.default_rng(0).normal(0, 0.01, 121), index=idx)
    res = run_stress_tests(assets, {"A": 1.0}, m, vol_multipliers=(4.0,), scenarios={})
    assert res.vol_shocks.loc[4.0, "floor_binding"]
    assert any("floored" in w for w in res.warnings)


def test_vol_shock_total_loss_gives_minus_100_percent_drawdown() -> None:
    r = pd.Series([0.001] * 60 + [-0.30] + [0.001] * 60, index=_dates(121))
    assets = pd.DataFrame({"A": r}, index=r.index)
    m = pd.Series(np.random.default_rng(0).normal(0, 0.01, 121), index=r.index)
    res = run_stress_tests(assets, {"A": 1.0}, m, vol_multipliers=(4.0,), scenarios={})
    assert res.vol_shocks.loc[4.0, "max_drawdown"] == pytest.approx(-1.0, abs=1e-12)


def test_internal_drawdown_matches_shared_helper_when_equity_positive() -> None:
    from risk.drawdown import max_drawdown
    from risk.stress_testing import _max_drawdown_from_returns

    rng = np.random.default_rng(6)
    for _ in range(25):
        r = pd.Series(rng.normal(0.0005, 0.02, 300))
        eq = pd.concat([pd.Series([1.0]), (1.0 + r).cumprod()], ignore_index=True)
        assert _max_drawdown_from_returns(r) == pytest.approx(max_drawdown(eq), abs=1e-14)


def test_vol_shock_max_drawdown_is_worse_with_higher_multiplier_on_real_data(real_prices) -> None:
    res = run_stress_tests_from_prices(real_prices, REAL_WEIGHTS)
    mdd = res.vol_shocks["max_drawdown"].to_numpy()
    assert (np.diff(mdd) < 0).all()


# ---------------------------------------------------------------------------
# Historical scenarios and worst windows
# ---------------------------------------------------------------------------
def test_historical_scenario_exclusive_start_inclusive_end_golden() -> None:
    idx = pd.bdate_range("2022-03-01", periods=8)
    a = [0.01, -0.10, -0.20, 0.05, 0.02, -0.01, 0.03, 0.00]
    b = [0.00, -0.05, -0.10, 0.02, 0.01, 0.00, 0.01, 0.00]
    assets = pd.DataFrame({"A": a, "B": b}, index=idx)
    m = pd.Series(np.random.default_rng(0).normal(0, 0.01, 8), index=idx)
    # Window (idx[1], idx[3]] -> rows 2 and 3 only.
    scen = {"drop": (idx[1], idx[3])}
    # Needs >= MIN_OBSERVATIONS_LOAD rows for betas, so pad history before the window.
    pad_idx = pd.bdate_range(end="2022-02-28", periods=80)
    pad = pd.DataFrame(
        {"A": np.random.default_rng(1).normal(0, 0.01, 80), "B": np.random.default_rng(2).normal(0, 0.01, 80)},
        index=pad_idx,
    )
    full = pd.concat([pad, assets])
    mfull = pd.Series(np.random.default_rng(3).normal(0, 0.01, len(full)), index=full.index)
    res = run_stress_tests(full, {"A": 0.6, "B": 0.4}, mfull, scenarios=scen, horizons=(1,))
    row = res.historical_scenarios.loc["drop"]
    assert row["n_days"] == 2
    a_total = (1 - 0.20) * (1 + 0.05) - 1.0
    b_total = (1 - 0.10) * (1 + 0.02) - 1.0
    cw = (1 + 0.6 * -0.20 + 0.4 * -0.10) * (1 + 0.6 * 0.05 + 0.4 * 0.02) - 1.0
    assert res.scenario_asset_returns.loc["drop", "A"] == pytest.approx(a_total, abs=1e-14)
    assert res.scenario_asset_returns.loc["drop", "B"] == pytest.approx(b_total, abs=1e-14)
    assert row["constant_weight_return"] == pytest.approx(cw, abs=1e-14)
    assert row["buy_and_hold_return"] == pytest.approx(0.6 * a_total + 0.4 * b_total, abs=1e-14)
    assert row["value_change"] == pytest.approx(cw * 10_000.0, abs=1e-9)
    first_day = 0.6 * -0.20 + 0.4 * -0.10
    assert row["max_drawdown"] == pytest.approx(min(first_day, cw), abs=1e-14)


def test_historical_scenarios_match_plain_python_on_real_data(real_prices) -> None:
    res = run_stress_tests_from_prices(real_prices, REAL_WEIGHTS)
    rets = simple_returns(real_prices, drop_first=True)
    assert set(res.historical_scenarios.index) == set(config.STRESS_HISTORICAL_SCENARIOS)
    for name, (s, e) in config.STRESS_HISTORICAL_SCENARIOS.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e)
        cw, n = 1.0, 0
        per_asset = {a: 1.0 for a in REAL_WEIGHTS}
        for ts, row in rets.iterrows():
            if s_ts < ts <= e_ts:
                day = sum(REAL_WEIGHTS[a] * row[a] for a in REAL_WEIGHTS)
                cw *= 1.0 + day
                for a in REAL_WEIGHTS:
                    per_asset[a] *= 1.0 + row[a]
                n += 1
        out = res.historical_scenarios.loc[name]
        assert out["n_days"] == n
        assert out["constant_weight_return"] == pytest.approx(cw - 1.0, abs=1e-12)
        bh = sum(REAL_WEIGHTS[a] * (per_asset[a] - 1.0) for a in REAL_WEIGHTS)
        assert out["buy_and_hold_return"] == pytest.approx(bh, abs=1e-12)


def test_scenario_outside_data_is_skipped_with_warning_and_bad_dates_raise() -> None:
    assets, m = _synthetic()
    res = run_stress_tests(assets, {"A": 1.0, "B": 0.0, "C": 0.0}, m,
                           scenarios={"old": ("1999-01-01", "1999-03-01")})
    assert res.historical_scenarios.empty
    assert any("skipped" in w for w in res.warnings)
    with pytest.raises(ValueError, match="before end"):
        run_stress_tests(assets, {"A": 1.0, "B": 0.0, "C": 0.0}, m,
                         scenarios={"rev": (assets.index[50], assets.index[10])})
    with pytest.raises(ValueError, match="invalid dates"):
        run_stress_tests(assets, {"A": 1.0, "B": 0.0, "C": 0.0}, m, scenarios={"bad": ("not-a-date", "2021-06-01")})
    empty = run_stress_tests(assets, {"A": 1.0, "B": 0.0, "C": 0.0}, m, scenarios={})
    assert empty.historical_scenarios.empty


def test_empirical_worst_windows_match_brute_force() -> None:
    rng = np.random.default_rng(8)
    idx = _dates(260)
    assets = pd.DataFrame({"A": rng.normal(0, 0.015, 260), "B": rng.normal(0, 0.01, 260)}, index=idx)
    m = pd.Series(rng.normal(0, 0.01, 260), index=idx)
    w = {"A": 0.7, "B": 0.3}
    res = run_stress_tests(assets, w, m, horizons=(1, 5, 21), scenarios={})
    port = [0.7 * a + 0.3 * b for a, b in zip(assets["A"], assets["B"])]
    for h in (1, 5, 21):
        best, best_end = None, None
        for i in range(len(port) - h + 1):
            g = 1.0
            for x in port[i:i + h]:
                g *= 1.0 + x
            if best is None or g - 1.0 < best:
                best, best_end = g - 1.0, idx[i + h - 1]
        assert res.empirical_worst.loc[h, "worst_return"] == pytest.approx(best, abs=1e-12)
        assert res.empirical_worst.loc[h, "window_end"] == best_end


def test_horizon_longer_than_sample_is_skipped_with_warning() -> None:
    assets, m = _synthetic(n=100)
    res = run_stress_tests(assets, {"A": 1.0, "B": 0.0, "C": 0.0}, m, horizons=(5, 500), scenarios={})
    assert list(res.empirical_worst.index) == [5]
    assert any("Horizon 500" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# Real-data integration, wrappers, hygiene
# ---------------------------------------------------------------------------
def test_real_data_betas_match_plain_python_and_spy_is_one(real_prices) -> None:
    res = run_stress_tests_from_prices(real_prices, REAL_WEIGHTS)
    rets = simple_returns(real_prices, drop_first=True)
    mk = rets["SPY"].tolist()
    mm = sum(mk) / len(mk)
    var_m = sum((x - mm) ** 2 for x in mk) / (len(mk) - 1)
    total = 0.0
    for a, wt in REAL_WEIGHTS.items():
        y = rets[a].tolist()
        my = sum(y) / len(y)
        beta = sum((p - mm) * (q - my) for p, q in zip(mk, y)) / (len(mk) - 1) / var_m
        assert res.betas.loc[a, "beta"] == pytest.approx(beta, abs=1e-10)
        total += wt * beta
    assert res.betas.loc["SPY", "beta"] == pytest.approx(1.0, abs=1e-12)
    assert res.portfolio_beta == pytest.approx(total, abs=1e-10)
    assert res.market_shocks.loc[-0.2, "portfolio_return"] == pytest.approx(-0.2 * total, abs=1e-10)


def test_wrappers_agree(real_prices) -> None:
    a = run_stress_tests_from_prices(real_prices, REAL_WEIGHTS)
    pr = compute_portfolio(real_prices, REAL_WEIGHTS)
    market = simple_returns(real_prices, drop_first=True)["SPY"]
    b = run_stress_tests_for_portfolio(pr, market)
    assert a.portfolio_beta == pytest.approx(b.portfolio_beta, abs=1e-14)
    pd.testing.assert_frame_equal(a.market_shocks, b.market_shocks)
    pd.testing.assert_frame_equal(a.vol_shocks, b.vol_shocks)
    assert b.params["initial_capital"] == pr.initial_capital


def test_disclaimer_and_result_type(real_prices) -> None:
    res = run_stress_tests_from_prices(real_prices, REAL_WEIGHTS)
    assert isinstance(res, StressTestResult)
    assert res.disclaimer == "Hypothetical stress scenarios, not predictions." == DISCLAIMER


def test_no_warning_escapes_even_on_short_sample() -> None:
    assets, m = _synthetic(n=120)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = run_stress_tests(assets, {"A": 0.5, "B": 0.25, "C": 0.25}, m, scenarios={})
    assert any("observations" in w for w in res.warnings)


def test_inputs_are_not_mutated() -> None:
    assets, m = _synthetic()
    assets_c, m_c = assets.copy(deep=True), m.copy(deep=True)
    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    w_c = dict(w)
    run_stress_tests(assets, w, m)
    pd.testing.assert_frame_equal(assets, assets_c)
    pd.testing.assert_series_equal(m, m_c)
    assert w == w_c


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"market_shocks": (-1.0,)}, "strictly between"),
        ({"market_shocks": (-0.2, -0.2)}, "duplicate"),
        ({"market_shocks": ()}, "empty"),
        ({"market_shocks": (float("nan"),)}, "finite"),
        ({"market_shocks": (True,)}, "finite"),
        ({"market_shocks": "abc"}, "iterable"),
        ({"vol_multipliers": (0.0,)}, "> 0"),
        ({"vol_multipliers": (-1.0,)}, "> 0"),
        ({"vol_multipliers": (2.0, 2.0)}, "duplicate"),
        ({"horizons": (0,)}, "positive integers"),
        ({"horizons": (1.5,)}, "positive integers"),
        ({"initial_capital": 0.0}, "initial_capital"),
        ({"initial_capital": True}, "initial_capital"),
        ({"initial_capital": float("inf")}, "initial_capital"),
    ],
)
def test_invalid_parameters_raise(kwargs: dict, match: str) -> None:
    assets, m = _synthetic()
    with pytest.raises(ValueError, match=match):
        run_stress_tests(assets, {"A": 0.5, "B": 0.3, "C": 0.2}, m, **kwargs)


def test_invalid_inputs_raise() -> None:
    assets, m = _synthetic()
    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    with pytest.raises(ValueError, match="sum"):
        run_stress_tests(assets, {"A": 0.5, "B": 0.3, "C": 0.3}, m)
    with pytest.raises(ValueError, match="missing"):
        run_stress_tests(assets, {"A": 0.5, "Q": 0.5}, m)
    bad = assets.copy()
    bad.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_stress_tests(bad, w, m)
    bad = assets.copy()
    bad.iloc[3, 0] = -1.0
    with pytest.raises(ValueError, match="-100%"):
        run_stress_tests(bad, w, m)
    with pytest.raises(ValueError, match="DataFrame"):
        run_stress_tests(assets["A"], w, m)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Series"):
        run_stress_tests(assets, w, m.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero variance"):
        run_stress_tests(assets, w, pd.Series(0.001, index=m.index))
    with pytest.raises(ValueError, match="at least"):
        run_stress_tests(assets.iloc[:30], w, m.iloc[:30])
    shuffled = assets.iloc[::-1]
    with pytest.raises(ValueError, match="increasing"):
        run_stress_tests(shuffled, w, m)


def test_from_prices_requires_market_ticker(real_prices) -> None:
    with pytest.raises(ValueError, match="Market ticker"):
        run_stress_tests_from_prices(real_prices, REAL_WEIGHTS, market_ticker="QQQ")
    with pytest.raises(ValueError, match="DataFrame"):
        run_stress_tests_from_prices(None, REAL_WEIGHTS)  # type: ignore[arg-type]
