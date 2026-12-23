"""Unit tests for Phase 5 Monte Carlo simulation engine (simulation.monte_carlo).

Covers golden values, statistical convergence checks (in standard errors),
global RNG isolation, brute-force loop cross-check, bootstrap mode, caps,
validation errors, immutability, and mandatory disclaimer text.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from portfolio.portfolio_manager import compute_portfolio
from simulation.monte_carlo import (
    DISCLAIMER,
    MonteCarloResult,
    _compute_path_max_drawdowns,
    _paths_from_shocks,
    calibrate_log_parameters,
    implied_expected_annual_return,
    run_monte_carlo,
)


def _std_norm_cdf(x: float) -> float:
    """Exact standard normal CDF via stdlib math.erfc (no SciPy dependency)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# Golden Value Tests
# ---------------------------------------------------------------------------
def test_golden_calibration_constant_and_override() -> None:
    """Verify calibration, constant returns, and user override against hand values."""
    # Golden calibration r = [0.01, -0.02, 0.03, -0.01, 0.02]
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
    mu, sigma = calibrate_log_parameters(r)
    assert mu == pytest.approx(0.005811743444, abs=1e-9)
    assert sigma == pytest.approx(0.020646747603, abs=1e-9)
    assert implied_expected_annual_return(mu, sigma) == pytest.approx(
        3.564329657714, abs=1e-6
    )

    # Constant returns [0.01]*10 -> mu = ln(1.01), sigma = 0
    const_r = pd.Series([0.01] * 10)
    mu_c, sigma_c = calibrate_log_parameters(const_r)
    assert mu_c == pytest.approx(math.log(1.01), abs=1e-12)
    assert mu_c == pytest.approx(0.009950330853, abs=1e-9)
    assert sigma_c == pytest.approx(0.0, abs=1e-15)

    # Override: E = 0.08, sigma_a = 0.20
    res_ov = run_monte_carlo(
        returns=None,
        initial_investment=10_000.0,
        n_simulations=10,
        horizon_days=5,
        seed=1,
        mode="gbm",
        expected_annual_return=0.08,
        annual_volatility=0.20,
    )
    assert res_ov.params["sigma_daily"] == pytest.approx(0.012598815767, abs=1e-9)
    assert res_ov.params["mu_log_daily"] == pytest.approx(0.000226035878, abs=1e-9)
    assert res_ov.summary["implied_expected_annual_return"] == pytest.approx(0.08, abs=1e-12)
    assert res_ov.params["calibration_basis"] == "user_override"


def test_golden_fixed_shocks_and_zero_sigma_deterministic() -> None:
    """Fixed shocks z=[[1,-1,0]], v0=100, mu=0.001, sigma=0.02 match exact values."""
    z = np.array([[1.0, -1.0, 0.0]])
    paths = _paths_from_shocks(z, v0=100.0, mu=0.001, sigma=0.02)
    expected = np.array([[100.0, 102.12220516, 100.20020013, 100.30045045]])
    np.testing.assert_allclose(paths, expected, atol=1e-6)

    mdds = _compute_path_max_drawdowns(paths)
    assert mdds[0] == pytest.approx(-0.018820637757, abs=1e-9)

    # sigma = 0 -> deterministic path V0 * exp(mu * t)
    res_zero = run_monte_carlo(
        returns=pd.Series([0.01] * 10),
        initial_investment=1000.0,
        n_simulations=5,
        horizon_days=10,
        seed=7,
        mode="gbm",
    )
    mu_expected = math.log(1.01)
    t_arr = np.arange(11, dtype="float64")
    expected_det = 1000.0 * np.exp(mu_expected * t_arr)
    for i in range(5):
        np.testing.assert_allclose(res_zero.paths[i], expected_det, atol=1e-12, rtol=1e-12)
    assert any("Zero volatility" in w for w in res_zero.warnings)


# ---------------------------------------------------------------------------
# Statistical Convergence Tests (fixed seed, SE-based tolerances)
# ---------------------------------------------------------------------------
def test_gbm_statistical_convergence_large_sample() -> None:
    """Verify log-return moments, E[V_T], median(V_T), and P(loss) within SE bounds."""
    mu_d = 0.0005
    sigma_d = 0.012
    v0 = 10_000.0
    horizon = 252
    n_sims = 20_000
    expected_ann = math.exp(horizon * (mu_d + 0.5 * sigma_d * sigma_d)) - 1.0
    annual_vol = sigma_d * math.sqrt(horizon)

    res = run_monte_carlo(
        returns=None,
        initial_investment=v0,
        n_simulations=n_sims,
        horizon_days=horizon,
        seed=2025,
        mode="gbm",
        expected_annual_return=expected_ann,
        annual_volatility=annual_vol,
    )
    assert isinstance(res, MonteCarloResult)
    assert res.paths.shape == (n_sims, horizon + 1)
    assert np.all(res.paths[:, 0] == v0)

    log_terminal = np.log(res.terminal_values / v0)
    theo_log_mean = horizon * mu_d
    theo_log_std = sigma_d * math.sqrt(horizon)
    se_log_mean = theo_log_std / math.sqrt(n_sims)

    assert abs(np.mean(log_terminal) - theo_log_mean) <= 4.0 * se_log_mean
    assert abs(np.std(log_terminal, ddof=1) - theo_log_std) / theo_log_std <= 0.03

    # E[V_T] / V0 ~= exp(252*(mu + sigma^2/2)) = 1.15505
    theo_mean_ratio = math.exp(horizon * (mu_d + 0.5 * sigma_d * sigma_d))
    assert theo_mean_ratio == pytest.approx(1.15505, abs=1e-4)
    mc_mean_ratio = float(np.mean(res.terminal_values) / v0)
    se_mean_ratio = float(np.std(res.terminal_values / v0, ddof=1) / math.sqrt(n_sims))
    assert abs(mc_mean_ratio - theo_mean_ratio) <= 4.0 * se_mean_ratio

    # median(V_T) / V0 ~= exp(252*mu) = 1.13428 within 2%
    theo_median_ratio = math.exp(horizon * mu_d)
    assert theo_median_ratio == pytest.approx(1.13428, abs=1e-4)
    mc_median_ratio = float(np.median(res.terminal_values) / v0)
    assert abs(mc_median_ratio - theo_median_ratio) / theo_median_ratio <= 0.02

    # P(loss) ~= Phi(-252*mu / (sigma*sqrt(252))) = 0.25417 within 4 binomial SEs
    p_loss_theo = _std_norm_cdf(-theo_log_mean / theo_log_std)
    assert p_loss_theo == pytest.approx(0.25417, abs=1e-4)
    se_p = math.sqrt(p_loss_theo * (1.0 - p_loss_theo) / n_sims)
    assert abs(res.summary["probability_of_loss"] - p_loss_theo) <= 4.0 * se_p

    # Bands strictly monotone at every t
    b = res.bands
    assert (b["p5"] <= b["p25"]).all()
    assert (b["p25"] <= b["p50"]).all()
    assert (b["p50"] <= b["p75"]).all()
    assert (b["p75"] <= b["p95"]).all()


# ---------------------------------------------------------------------------
# RNG Isolation, Brute-Force Cross-Check, Bootstrap, Validation, Disclaimer
# ---------------------------------------------------------------------------
def test_seed_reproducibility_and_global_rng_untouched() -> None:
    """Same seed matches identically; different seed differs; global RNG untouched."""
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02] * 60)
    np.random.seed(999)
    state_before = np.random.get_state()

    res_a = run_monte_carlo(r, n_simulations=100, horizon_days=30, seed=42)
    res_b = run_monte_carlo(r, n_simulations=100, horizon_days=30, seed=42)
    res_c = run_monte_carlo(r, n_simulations=100, horizon_days=30, seed=99)

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    np.testing.assert_array_equal(res_a.paths, res_b.paths)
    assert not np.array_equal(res_a.paths, res_c.paths)


def test_bruteforce_loop_matches_paths_from_shocks() -> None:
    """Plain Python loop matches vectorised _paths_from_shocks to 1e-12."""
    rng = np.random.default_rng(7)
    z = rng.standard_normal(size=(8, 12))
    v0, mu, sigma = 10_000.0, 0.0004, 0.015

    vec_paths = _paths_from_shocks(z, v0=v0, mu=mu, sigma=sigma)

    bf_paths = np.zeros_like(vec_paths)
    for i in range(z.shape[0]):
        bf_paths[i, 0] = v0
        for t in range(z.shape[1]):
            bf_paths[i, t + 1] = bf_paths[i, t] * math.exp(mu + sigma * float(z[i, t]))

    np.testing.assert_allclose(vec_paths, bf_paths, atol=1e-12, rtol=1e-12)


def test_bootstrap_mode_constant_and_real_sample() -> None:
    """Bootstrap on constant returns is deterministic; real sample is finite & reproducible."""
    const_r = pd.Series([0.005] * 20)
    res_c = run_monte_carlo(
        const_r, initial_investment=1000.0, n_simulations=5, horizon_days=10, mode="bootstrap", seed=42
    )
    expected = np.array([1000.0 * (1.005 ** t) for t in range(11)])
    for i in range(5):
        np.testing.assert_allclose(res_c.paths[i], expected, atol=1e-12, rtol=1e-12)

    sample = load_sample()
    pr = compute_portfolio(
        sample.prices,
        {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0},
        mode="constant_weight",
    )
    bs1 = run_monte_carlo(pr.portfolio_returns, n_simulations=200, horizon_days=63, mode="bootstrap", seed=123)
    bs2 = run_monte_carlo(pr.portfolio_returns, n_simulations=200, horizon_days=63, mode="bootstrap", seed=123)
    np.testing.assert_array_equal(bs1.paths, bs2.paths)
    assert np.isfinite(bs1.summary["terminal_p5"])
    assert np.isfinite(bs1.summary["terminal_median"])
    assert np.isfinite(bs1.summary["terminal_p95"])


def test_validation_caps_immutability_and_disclaimer() -> None:
    """All invalid arguments raise ValueError; inputs unchanged; disclaimer always present."""
    valid_r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
    snapshot = valid_r.copy(deep=True)

    for bad_n in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_simulations"):
            run_monte_carlo(valid_r, n_simulations=bad_n)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="horizon_days"):
        run_monte_carlo(valid_r, horizon_days=0)
    with pytest.raises(ValueError, match="initial_investment"):
        run_monte_carlo(valid_r, initial_investment=0.0)
    with pytest.raises(ValueError, match="initial_investment"):
        run_monte_carlo(valid_r, initial_investment=-100.0)
    with pytest.raises(ValueError, match="annual_volatility"):
        run_monte_carlo(valid_r, annual_volatility=-0.1)
    with pytest.raises(ValueError, match="NaN"):
        run_monte_carlo(pd.Series([0.01, np.nan, 0.02]))
    with pytest.raises(ValueError, match="<= -1.0"):
        run_monte_carlo(pd.Series([0.01, -1.0, 0.02]))
    with pytest.raises(ValueError, match="at least 2"):
        run_monte_carlo(pd.Series([0.01]))
    with pytest.raises(ValueError, match="bootstrap"):
        run_monte_carlo(valid_r, mode="bootstrap", expected_annual_return=0.08)
    with pytest.raises(ValueError, match="MAX_SIMULATIONS"):
        run_monte_carlo(valid_r, n_simulations=config.MAX_SIMULATIONS + 1, horizon_days=1)
    with pytest.raises(ValueError, match="MAX_HORIZON_DAYS"):
        run_monte_carlo(valid_r, n_simulations=1, horizon_days=config.MAX_HORIZON_DAYS + 1)
    with pytest.raises(ValueError, match="MAX_TOTAL_CELLS"):
        run_monte_carlo(valid_r, n_simulations=20_000, horizon_days=2_000)

    res = run_monte_carlo(valid_r, n_simulations=20, horizon_days=10, seed=42)
    pd.testing.assert_series_equal(valid_r, snapshot)
    assert DISCLAIMER in res.disclaimer
    assert DISCLAIMER in res.describe()
    assert any("Short calibration sample" in w for w in res.warnings)
    assert any("exceeds calibration window" in w for w in res.warnings)
