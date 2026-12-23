"""Portfolio-level Monte Carlo scenario engine (GBM and IID Bootstrap).

Conventions (``docs/methodology.md`` Section 9):
  - Daily steps (``dt = 1`` trading day) in log space:
    ``x_t = mu_log_daily + sigma_daily * Z_t``, ``V_t = V0 * exp(sum x)``.
  - Equivalence to continuous GBM ``S_{t+dt} = S_t * exp[(mu_gbm - sigma_a^2/2) dt + sigma_a sqrt(dt) Z]``:
    ``mu_log_daily = (mu_gbm - sigma_a^2 / 2) / 252``, ``sigma_daily = sigma_a / sqrt(252)``.
  - Default calibration from historical simple daily returns ``R``:
    ``l = ln(1 + R)``, ``mu = mean(l)``, ``sigma = std(l, ddof=1)``.
  - Optional bootstrap mode resamples historical daily log returns i.i.d. with
    replacement for non-normal / fat-tail comparison.
  - Seeded ``numpy.random.default_rng`` only (never touches global NumPy RNG).
  - Complexity: ``O(S * H)`` time and memory (vectorised, no Python loops over paths).

Model-based scenarios, not predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

import config

DISCLAIMER: str = "Model-based scenarios, not predictions."
SimMode = Literal["gbm", "bootstrap"]
_VALID_MODES: tuple[str, ...] = ("gbm", "bootstrap")


@dataclass
class MonteCarloResult:
    """Output container returned by :func:`run_monte_carlo`.

    Attributes:
        paths: Simulated equity paths, float64 array of shape
            ``(n_simulations, horizon_days + 1)``, with column 0 equal to ``V0``.
        params: Dictionary of simulation and calibration parameters used.
        bands: DataFrame indexed ``0..horizon_days`` with columns
            ``["p5", "p25", "p50", "p75", "p95", "mean"]``.
        terminal_values: 1-D array of terminal wealth values ``paths[:, -1]``.
        summary: Summary metrics dictionary (median, mean, p5, p95,
            probability_of_loss, expected_shortfall_95, median_max_drawdown,
            p95_max_drawdown, implied_expected_annual_return,
            mu_standard_error_annual, drift_ci_95_annual).
        disclaimer: Mandatory label (always ``"Model-based scenarios, not predictions."``).
        warnings: Human-readable caveats collected during calibration/simulation.
    """

    paths: np.ndarray
    params: dict[str, Any]
    bands: pd.DataFrame
    terminal_values: np.ndarray
    summary: dict[str, Any]
    disclaimer: str = DISCLAIMER
    warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Return a concise text summary that always includes the disclaimer."""
        p = self.params
        s = self.summary
        return (
            f"MonteCarloResult(mode={p['mode']!r}, "
            f"calibration={p['calibration_basis']!r}, "
            f"n_simulations={p['n_simulations']}, "
            f"horizon_days={p['horizon_days']}, "
            f"seed={p['seed']}, "
            f"terminal_median={s['terminal_median']:,.2f}, "
            f"terminal_p5={s['terminal_p5']:,.2f}, "
            f"terminal_p95={s['terminal_p95']:,.2f}, "
            f"prob_loss={s['probability_of_loss']:.2%}) — {self.disclaimer}"
        )


def _validate_strict_int(value: int, name: str, min_value: int = 1) -> int:
    """Validate that a parameter is a strict integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}.")
    return value


def _validate_finite_float(value: float, name: str) -> float:
    """Validate that a scalar parameter is numeric and finite (rejecting booleans)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool ({value!r}).")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_returns_array(returns: pd.Series | np.ndarray) -> np.ndarray:
    """Convert and validate daily simple returns for log-return calibration."""
    if isinstance(returns, pd.Series):
        if not pd.api.types.is_numeric_dtype(returns.dtype) or pd.api.types.is_bool_dtype(returns.dtype):
            raise ValueError(f"returns must be numeric, got dtype {returns.dtype}.")
        arr = returns.to_numpy(dtype="float64", copy=True)
    elif isinstance(returns, np.ndarray):
        if returns.ndim != 1:
            raise ValueError(f"returns array must be 1-D, got shape {returns.shape}.")
        if returns.dtype == bool or not np.issubdtype(returns.dtype, np.number):
            raise ValueError(f"returns array must be numeric, got dtype {returns.dtype}.")
        arr = returns.astype("float64", copy=True)
    else:
        raise ValueError(
            f"returns must be a pandas Series or 1-D numpy ndarray, got {type(returns).__name__}."
        )

    if len(arr) < 2:
        raise ValueError(f"returns must contain at least 2 observations, got {len(arr)}.")
    if np.isnan(arr).any():
        raise ValueError("returns contains NaN value(s); clean data before simulating.")
    if not np.isfinite(arr).all():
        raise ValueError("returns contains infinite value(s).")
    if (arr <= -1.0).any():
        raise ValueError("returns contains value(s) <= -1.0; log return ln(1 + R) is undefined.")
    return arr


def _paths_from_shocks(
    z: np.ndarray,
    v0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Generate equity paths from pre-supplied standard-normal shocks ``z``.

    Formula:
        $$x_t = \\mu + \\sigma Z_t, \\quad V_0 = v_0, \\quad V_t = v_0 \\exp\\left(\\sum_{s=1}^{t} x_s\\right)$$

    Vectorised ``O(S * H)`` implementation with no Python loops over paths.

    Args:
        z: 2-D float array of shape ``(n_simulations, horizon_days)``.
        v0: Strictly positive starting portfolio value.
        mu: Daily log drift ``mu_log_daily``.
        sigma: Daily log-return volatility ``sigma_daily`` (``>= 0``).

    Returns:
        Array of shape ``(n_simulations, horizon_days + 1)`` with column 0 == ``v0``.
    """
    z_arr = np.asarray(z, dtype="float64")
    if z_arr.ndim != 2 or z_arr.shape[0] < 1 or z_arr.shape[1] < 1:
        raise ValueError(f"z must be a non-empty 2-D array, got shape {z_arr.shape}.")
    if not np.isfinite(z_arr).all():
        raise ValueError("z contains NaN or infinite value(s).")
    v0_val = _validate_finite_float(v0, "v0")
    if v0_val <= 0.0:
        raise ValueError(f"v0 must be > 0, got {v0_val}.")
    mu_val = _validate_finite_float(mu, "mu")
    sigma_val = _validate_finite_float(sigma, "sigma")
    if sigma_val < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma_val}.")

    n_sims, horizon = z_arr.shape
    log_increments = mu_val + sigma_val * z_arr
    cum_log = np.cumsum(log_increments, axis=1)

    paths = np.empty((n_sims, horizon + 1), dtype="float64")
    paths[:, 0] = v0_val
    paths[:, 1:] = v0_val * np.exp(cum_log)
    return paths


def _paths_from_log_increments(log_increments: np.ndarray, v0: float) -> np.ndarray:
    """Build equity paths from arbitrary 2-D daily log-return increments."""
    n_sims, horizon = log_increments.shape
    cum_log = np.cumsum(log_increments, axis=1)
    paths = np.empty((n_sims, horizon + 1), dtype="float64")
    paths[:, 0] = v0
    paths[:, 1:] = v0 * np.exp(cum_log)
    return paths


def calibrate_log_parameters(
    returns: pd.Series | np.ndarray,
) -> tuple[float, float]:
    """Estimate daily log drift and volatility from simple daily returns.

    Formula:
        $$l_t = \\ln(1 + R_t), \\quad \\mu = \\text{mean}(l), \\quad \\sigma = \\text{std}(l, \\text{ddof}=1)$$

    Args:
        returns: Daily simple returns (at least 2 finite observations, all > -1).

    Returns:
        Tuple ``(mu_log_daily, sigma_daily)``.
    """
    r_arr = _validate_returns_array(returns)
    log_rets = np.log1p(r_arr)
    mu = float(np.mean(log_rets))
    sigma = float(np.std(log_rets, ddof=1))
    return mu, sigma


def implied_expected_annual_return(
    mu_log_daily: float,
    sigma_daily: float,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute implied simple expected annual return from daily log parameters.

    Formula:
        $$E = \\exp\\left(252 \\left(\\mu_{\\log,\\text{daily}} + \\tfrac{1}{2}\\sigma_d^2\\right)\\right) - 1$$
    """
    mu_val = _validate_finite_float(mu_log_daily, "mu_log_daily")
    sigma_val = _validate_finite_float(sigma_daily, "sigma_daily")
    if sigma_val < 0.0:
        raise ValueError(f"sigma_daily must be >= 0, got {sigma_val}.")
    return float(math.exp(trading_days * (mu_val + 0.5 * sigma_val * sigma_val)) - 1.0)


def _compute_path_max_drawdowns(paths: np.ndarray) -> np.ndarray:
    """Compute maximum drawdown per simulated path (vectorised, includes V0)."""
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = paths / running_max - 1.0
    mdds = np.min(drawdowns, axis=1)
    return np.where(mdds == 0.0, 0.0, mdds)


def run_monte_carlo(
    returns: pd.Series | np.ndarray | None = None,
    initial_investment: float = 10_000.0,
    n_simulations: int = 1_000,
    horizon_days: int = config.TRADING_DAYS,
    seed: int = 42,
    mode: SimMode = "gbm",
    expected_annual_return: float | None = None,
    annual_volatility: float | None = None,
    trading_days: int = config.TRADING_DAYS,
) -> MonteCarloResult:
    """Run vectorised portfolio-level Monte Carlo simulation (GBM or Bootstrap).

    Args:
        returns: Historical daily simple returns (e.g. ``PortfolioResult.portfolio_returns``).
            Required unless ``mode="gbm"`` and **both** ``expected_annual_return``
            and ``annual_volatility`` are supplied.
        initial_investment: Starting portfolio value ``V0`` (must be finite and > 0).
        n_simulations: Number of simulated paths (1 .. ``config.MAX_SIMULATIONS``).
        horizon_days: Forecast horizon in trading days (1 .. ``config.MAX_HORIZON_DAYS``).
        seed: Integer RNG seed for ``numpy.random.default_rng`` (default ``42``).
        mode: ``"gbm"`` (default) or ``"bootstrap"``.
        expected_annual_return: Optional simple expected annual return override ``E``
            (``E[V_252 / V_0] = 1 + E``). Not allowed in ``"bootstrap"`` mode.
        annual_volatility: Optional annual volatility override ``sigma_a`` (>= 0).
            Not allowed in ``"bootstrap"`` mode.
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        :class:`MonteCarloResult` labelled ``"Model-based scenarios, not predictions."``.

    Raises:
        ValueError: On invalid arguments, NaN/inf inputs, ``R <= -1``,
            override + bootstrap, or exceeding resource caps.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}.")

    v0 = _validate_finite_float(initial_investment, "initial_investment")
    if v0 <= 0.0:
        raise ValueError(f"initial_investment must be > 0, got {v0}.")

    n_sims = _validate_strict_int(n_simulations, "n_simulations", min_value=1)
    horizon = _validate_strict_int(horizon_days, "horizon_days", min_value=1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    if n_sims > config.MAX_SIMULATIONS:
        raise ValueError(
            f"n_simulations={n_sims} exceeds MAX_SIMULATIONS={config.MAX_SIMULATIONS}."
        )
    if horizon > config.MAX_HORIZON_DAYS:
        raise ValueError(
            f"horizon_days={horizon} exceeds MAX_HORIZON_DAYS={config.MAX_HORIZON_DAYS}."
        )
    total_cells = n_sims * (horizon + 1)
    if total_cells > config.MAX_TOTAL_CELLS:
        raise ValueError(
            f"Total path cells ({n_sims} * {horizon + 1} = {total_cells:,}) "
            f"exceeds MAX_TOTAL_CELLS={config.MAX_TOTAL_CELLS:,}."
        )

    has_e_override = expected_annual_return is not None
    has_vol_override = annual_volatility is not None
    if mode == "bootstrap" and (has_e_override or has_vol_override):
        raise ValueError(
            "Parameter overrides (expected_annual_return / annual_volatility) "
            "cannot be combined with mode='bootstrap'."
        )

    if returns is None:
        if mode == "bootstrap" or not (has_e_override and has_vol_override):
            raise ValueError(
                "returns must be provided unless mode='gbm' and both "
                "expected_annual_return and annual_volatility are supplied."
            )
        log_rets: np.ndarray | None = None
        n_obs: int | None = None
        mu_hist: float | None = None
        sigma_hist: float | None = None
    else:
        r_arr = _validate_returns_array(returns)
        log_rets = np.log1p(r_arr)
        n_obs = len(log_rets)
        mu_hist = float(np.mean(log_rets))
        sigma_hist = float(np.std(log_rets, ddof=1))

    # Determine final (mu_log_daily, sigma_daily) and calibration basis
    if has_vol_override:
        sigma_a = _validate_finite_float(annual_volatility, "annual_volatility")  # type: ignore[arg-type]
        if sigma_a < 0.0:
            raise ValueError(f"annual_volatility must be >= 0, got {sigma_a}.")
        sigma_d = sigma_a / math.sqrt(trading_days)
    else:
        assert sigma_hist is not None
        sigma_d = sigma_hist

    if has_e_override:
        exp_ann = _validate_finite_float(expected_annual_return, "expected_annual_return")  # type: ignore[arg-type]
        if exp_ann <= -1.0:
            raise ValueError(f"expected_annual_return must be > -1.0, got {exp_ann}.")
        mu_d = math.log1p(exp_ann) / trading_days - 0.5 * (sigma_d ** 2)
    else:
        assert mu_hist is not None
        mu_d = mu_hist

    if has_e_override and has_vol_override:
        calibration_basis = "user_override"
    elif has_e_override:
        calibration_basis = "override_return_historical_vol"
    elif has_vol_override:
        calibration_basis = "historical_return_override_vol"
    else:
        calibration_basis = "historical"

    # Simulate using local seeded Generator (never touches global RNG state)
    rng = np.random.default_rng(seed)
    if mode == "gbm":
        shocks = rng.standard_normal(size=(n_sims, horizon))
        paths = _paths_from_shocks(shocks, v0=v0, mu=mu_d, sigma=sigma_d)
    else:
        assert log_rets is not None
        indices = rng.integers(0, len(log_rets), size=(n_sims, horizon))
        sampled_increments = log_rets[indices]
        paths = _paths_from_log_increments(sampled_increments, v0=v0)

    # Quantile bands across simulations at every step t = 0..horizon
    percentiles = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    bands = pd.DataFrame(
        {
            "p5": percentiles[0],
            "p25": percentiles[1],
            "p50": percentiles[2],
            "p75": percentiles[3],
            "p95": percentiles[4],
            "mean": np.mean(paths, axis=0),
        },
        index=pd.RangeIndex(0, horizon + 1, name="day"),
    )

    terminal = paths[:, -1].copy()
    horizon_ret = terminal / v0 - 1.0
    q05 = float(np.quantile(horizon_ret, 0.05, method="linear"))
    es_95 = -float(np.mean(horizon_ret[horizon_ret <= q05]))

    path_mdds = _compute_path_max_drawdowns(paths)
    median_mdd = float(np.median(path_mdds))
    # 95th-percentile worst drawdown = 5th percentile of signed (negative) MDD
    p95_worst_mdd = float(np.quantile(path_mdds, 0.05, method="linear"))

    implied_ann = implied_expected_annual_return(mu_d, sigma_d, trading_days=trading_days)

    if n_obs is not None:
        years_of_data = n_obs / trading_days
        se_annual = (sigma_d * math.sqrt(trading_days)) / math.sqrt(years_of_data)
        ann_log_drift = trading_days * mu_d
        drift_ci_95: tuple[float, float] | None = (
            float(ann_log_drift - 1.96 * se_annual),
            float(ann_log_drift + 1.96 * se_annual),
        )
    else:
        se_annual = float("nan")
        drift_ci_95 = None

    collected_warnings: list[str] = []
    if n_obs is not None and n_obs < config.MIN_OBSERVATIONS_RISK:
        collected_warnings.append(
            f"Short calibration sample: {n_obs} observation(s) "
            f"(recommended minimum is {config.MIN_OBSERVATIONS_RISK})."
        )
    if (
        n_obs is not None
        and not has_e_override
        and math.isfinite(se_annual)
        and se_annual > 0.0
        and abs(trading_days * mu_d) < 2.0 * se_annual
    ):
        collected_warnings.append(
            f"Historical annualised log drift ({trading_days * mu_d:+.2%}) is "
            f"within 2 standard errors (SE={se_annual:.2%}) and is statistically "
            "indistinguishable from zero."
        )
    if n_obs is not None and horizon > n_obs:
        collected_warnings.append(
            f"Simulation horizon ({horizon} days) exceeds calibration window ({n_obs} days)."
        )
    if sigma_d == 0.0:
        collected_warnings.append(
            "Zero volatility (sigma == 0): simulation produces a deterministic path."
        )

    params: dict[str, Any] = {
        "mode": mode,
        "calibration_basis": calibration_basis,
        "initial_investment": v0,
        "n_simulations": n_sims,
        "horizon_days": horizon,
        "seed": seed,
        "mu_log_daily": mu_d,
        "sigma_daily": sigma_d,
        "n_observations": n_obs,
        "trading_days": trading_days,
    }

    summary: dict[str, Any] = {
        "terminal_median": float(np.median(terminal)),
        "terminal_mean": float(np.mean(terminal)),
        "terminal_p5": float(np.quantile(terminal, 0.05, method="linear")),
        "terminal_p95": float(np.quantile(terminal, 0.95, method="linear")),
        "probability_of_loss": float(np.mean(terminal < v0)),
        "expected_shortfall_95": es_95,
        "median_max_drawdown": median_mdd,
        "p95_max_drawdown": p95_worst_mdd,
        "implied_expected_annual_return": implied_ann,
        "mu_standard_error_annual": se_annual,
        "drift_ci_95_annual": drift_ci_95,
    }

    return MonteCarloResult(
        paths=paths,
        params=params,
        bands=bands,
        terminal_values=terminal,
        summary=summary,
        disclaimer=DISCLAIMER,
        warnings=collected_warnings,
    )
