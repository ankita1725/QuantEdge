"""Hypothetical and historical stress testing for a weighted portfolio.

Conventions (``docs/methodology.md`` Section 14):
  - Market shock (single-factor, linear): asset ``i`` loses ``beta_i * m`` when the
    market moves ``m``, where ``beta_i = Cov(R_i, R_m) / Var(R_m)`` (simple daily
    returns, ``ddof=1``, estimated on the full sample). No alpha, no idiosyncratic
    term, no convexity. Each asset return is floored at ``-100%``.
  - Portfolio return under a shock is ``sum_i w_i * max(beta_i * m, -1)``; with no
    flooring this equals ``beta_p * m`` where ``beta_p = sum_i w_i * beta_i``.
  - Volatility shock with multiplier ``k``: ``R'_t = mean(R) + k * (R_t - mean(R))``.
    The mean is preserved and the standard deviation is scaled by exactly ``k``.
    Stressed returns are floored at ``-100%``.
  - Historical scenarios replay realised asset returns strictly after the start
    date up to and including the end date on the *current* weights.
  - Empirical worst windows are the worst compounded ``h``-day portfolio returns
    observed in the sample (descriptive, in-sample).
  - Weights are the portfolio's target (constant-weight) or initial (buy-and-hold)
    allocations, treated as a snapshot at the start of each scenario.

Hypothetical stress scenarios, not predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping
import warnings

import numpy as np
import pandas as pd

import config
from portfolio.allocation import validate_weights
from portfolio.portfolio_manager import PortfolioResult, normalize_weights_input
from risk import _validate_numeric_series
from risk.var_cvar import historical_cvar, historical_var

DISCLAIMER: str = "Hypothetical stress scenarios, not predictions."
_FLOOR: float = -1.0


@dataclass
class StressTestResult:
    """Output container returned by :func:`run_stress_tests`.

    Attributes:
        portfolio_beta: ``sum_i w_i * beta_i`` against the market series.
        betas: DataFrame indexed by asset with columns ``weight``, ``beta``,
            ``r_squared``, ``n_obs``, ``beta_contribution`` (``w_i * beta_i``).
        market_shocks: DataFrame indexed by shock with columns
            ``portfolio_return``, ``value_change``, ``ending_value``,
            ``floor_binding``.
        market_shock_contributions: DataFrame indexed by shock, one column per
            asset holding ``w_i * asset_return_i``. Rows sum to ``portfolio_return``.
        vol_shocks: DataFrame indexed by multiplier ``k`` (``1.0`` baseline first)
            with columns ``annualised_volatility``, ``var``, ``cvar``,
            ``max_drawdown``, ``floor_binding``.
        historical_scenarios: DataFrame indexed by scenario name with columns
            ``start``, ``end``, ``n_days``, ``constant_weight_return``,
            ``buy_and_hold_return``, ``max_drawdown``, ``value_change``.
        scenario_asset_returns: Compounded per-asset returns for each scenario.
        empirical_worst: DataFrame indexed by horizon (days) with columns
            ``worst_return``, ``window_end``.
        params: Parameters used.
        warnings: Human-readable caveats.
        disclaimer: Always ``"Hypothetical stress scenarios, not predictions."``.
    """

    portfolio_beta: float
    betas: pd.DataFrame
    market_shocks: pd.DataFrame
    market_shock_contributions: pd.DataFrame
    vol_shocks: pd.DataFrame
    historical_scenarios: pd.DataFrame
    scenario_asset_returns: pd.DataFrame
    empirical_worst: pd.DataFrame
    params: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _validate_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return v


def _validate_shocks(shocks: Any) -> list[float]:
    if isinstance(shocks, (str, bytes)) or not hasattr(shocks, "__iter__"):
        raise ValueError("market_shocks must be an iterable of numbers.")
    out = [_validate_number(s, "market shock") for s in shocks]
    if not out:
        raise ValueError("market_shocks cannot be empty.")
    bad = [s for s in out if s <= -1.0 or s >= 1.0]
    if bad:
        raise ValueError(f"market shocks must lie strictly between -1 and 1, got {bad}.")
    if len(set(out)) != len(out):
        raise ValueError("market_shocks contains duplicate values.")
    return out


def _validate_multipliers(mults: Any) -> list[float]:
    if isinstance(mults, (str, bytes)) or not hasattr(mults, "__iter__"):
        raise ValueError("vol_multipliers must be an iterable of numbers.")
    out = [_validate_number(m, "volatility multiplier") for m in mults]
    bad = [m for m in out if m <= 0.0]
    if bad:
        raise ValueError(f"volatility multipliers must be > 0, got {bad}.")
    if len(set(out)) != len(out):
        raise ValueError("vol_multipliers contains duplicate values.")
    return out


def _validate_horizons(horizons: Any) -> list[int]:
    if isinstance(horizons, (str, bytes)) or not hasattr(horizons, "__iter__"):
        raise ValueError("horizons must be an iterable of positive integers.")
    out: list[int] = []
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1:
            raise ValueError(f"horizons must be positive integers, got {h!r}.")
        out.append(int(h))
    if len(set(out)) != len(out):
        raise ValueError("horizons contains duplicate values.")
    return out


def _validate_return_frame(asset_returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty pandas DataFrame.")
    arr = asset_returns.to_numpy(dtype="float64")
    if np.isnan(arr).any():
        raise ValueError("asset_returns contains NaN value(s); clean data first.")
    if not np.isfinite(arr).all():
        raise ValueError("asset_returns contains infinite value(s).")
    if (arr <= -1.0).any():
        raise ValueError("asset_returns contains a value <= -100%.")
    if not asset_returns.index.is_monotonic_increasing or not asset_returns.index.is_unique:
        raise ValueError("asset_returns index must be strictly increasing and unique.")
    return asset_returns


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def estimate_betas(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
) -> pd.DataFrame:
    """OLS single-factor betas of each asset against the market.

    ``beta_i = Cov(R_i, R_m) / Var(R_m)`` with ``ddof=1`` on the inner-joined
    index. Returns a DataFrame with columns ``beta``, ``r_squared``, ``n_obs``.

    Raises:
        ValueError: On invalid inputs, fewer than ``MIN_OBSERVATIONS_LOAD``
            overlapping rows, or a (near-)constant market series.
    """
    _validate_return_frame(asset_returns)
    m = _validate_numeric_series(market_returns, name="market_returns", min_length=2)
    joined = asset_returns.join(m.rename("__market__"), how="inner")
    n = len(joined)
    if n < config.MIN_OBSERVATIONS_LOAD:
        raise ValueError(
            f"Beta estimation needs at least {config.MIN_OBSERVATIONS_LOAD} overlapping "
            f"observations; got {n}."
        )
    mk = joined["__market__"].to_numpy(dtype="float64")
    mk_c = mk - mk.mean()
    var_m = float(np.dot(mk_c, mk_c) / (n - 1))
    if var_m <= config.ZERO_VOLATILITY_TOLERANCE**2:
        raise ValueError("Market return series has (near) zero variance; beta is undefined.")

    rows: dict[str, dict[str, float]] = {}
    for col in asset_returns.columns:
        y = joined[col].to_numpy(dtype="float64")
        y_c = y - y.mean()
        cov = float(np.dot(y_c, mk_c) / (n - 1))
        beta = cov / var_m
        var_y = float(np.dot(y_c, y_c) / (n - 1))
        if var_y <= config.ZERO_VOLATILITY_TOLERANCE**2:
            r2 = float("nan")
        else:
            r2 = (cov * cov) / (var_y * var_m)
        rows[str(col)] = {"beta": beta, "r_squared": r2, "n_obs": float(n)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["n_obs"] = out["n_obs"].astype(int)
    return out


def _max_drawdown_from_returns(returns: pd.Series) -> float:
    """Maximum drawdown of ``cumprod(1 + R)`` with base level 1 (a total loss gives ``-1``).

    Unlike :func:`risk.drawdown.max_drawdown`, zero equity (a ``-100%`` day) is allowed.
    """
    levels = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype="float64"))])
    peaks = np.maximum.accumulate(levels)
    return float((levels / peaks - 1.0).min())


def _market_shock_tables(
    w: pd.Series,
    betas: pd.Series,
    shocks: list[float],
    initial_capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrib_rows = {}
    summary_rows = {}
    for s in shocks:
        raw = betas * s
        floored = raw.clip(lower=_FLOOR)
        contrib = w * floored
        pr = float(contrib.sum())
        contrib_rows[s] = contrib
        summary_rows[s] = {
            "portfolio_return": pr,
            "value_change": pr * initial_capital,
            "ending_value": initial_capital * (1.0 + pr),
            "floor_binding": bool((raw < _FLOOR).any()),
        }
    summary = pd.DataFrame.from_dict(summary_rows, orient="index")
    summary.index.name = "market_shock"
    contrib_df = pd.DataFrame.from_dict(contrib_rows, orient="index")
    contrib_df.index.name = "market_shock"
    return summary, contrib_df


def stressed_returns(returns: pd.Series, multiplier: float) -> tuple[pd.Series, bool]:
    """Apply the volatility shock ``R' = mean + k * (R - mean)`` with a ``-100%`` floor.

    Returns the stressed series (new object; input unchanged) and whether the floor bound.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    k = _validate_number(multiplier, "multiplier")
    if k <= 0.0:
        raise ValueError(f"multiplier must be > 0, got {multiplier!r}.")
    mu = float(s.mean())
    shocked = mu + k * (s - mu)
    binding = bool((shocked < _FLOOR).any())
    shocked = shocked.clip(lower=_FLOOR)
    return shocked, binding


def _vol_shock_table(
    port_ret: pd.Series,
    multipliers: list[float],
    confidence: float,
    caveats: list[str],
) -> pd.DataFrame:
    ordered = [1.0] + [k for k in multipliers if k != 1.0]
    rows: dict[float, dict[str, Any]] = {}
    for k in ordered:
        shocked, binding = stressed_returns(port_ret, k)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            var = historical_var(shocked, confidence)
            cvar = historical_cvar(shocked, confidence)
        for c in caught:
            msg = str(c.message)
            if msg not in caveats:
                caveats.append(msg)
        rows[k] = {
            "annualised_volatility": float(shocked.std(ddof=1) * math.sqrt(config.TRADING_DAYS)),
            "var": var,
            "cvar": cvar,
            "max_drawdown": _max_drawdown_from_returns(shocked),
            "floor_binding": binding,
        }
        if binding:
            caveats.append(
                f"Volatility multiplier {k:g} pushed at least one daily return below -100%; "
                "those days were floored at -100% (reported volatility is below k * baseline)."
            )
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "vol_multiplier"
    return out


def _window_returns(
    asset_returns: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    idx = asset_returns.index
    return asset_returns.loc[(idx > start) & (idx <= end)]


def _historical_scenario_tables(
    asset_returns: pd.DataFrame,
    w: pd.Series,
    scenarios: Mapping[str, tuple[Any, Any]],
    initial_capital: float,
    caveats: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: dict[str, dict[str, Any]] = {}
    asset_rows: dict[str, pd.Series] = {}
    first, last = asset_returns.index[0], asset_returns.index[-1]
    for name, bounds in scenarios.items():
        try:
            start, end = pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])
        except Exception as exc:  # noqa: BLE001 - re-raised as a clear ValueError
            raise ValueError(f"Scenario {name!r} has invalid dates {bounds!r}.") from exc
        if start >= end:
            raise ValueError(f"Scenario {name!r}: start must be before end ({start} >= {end}).")
        if start < first or end > last:
            caveats.append(
                f"Scenario {name!r} ({start.date()} to {end.date()}) is not fully covered by the "
                f"data ({first.date()} to {last.date()}) and was skipped."
            )
            continue
        win = _window_returns(asset_returns, start, end)
        if len(win) < 2:
            caveats.append(f"Scenario {name!r} contains fewer than 2 trading days and was skipped.")
            continue
        asset_total = (1.0 + win).prod(axis=0) - 1.0
        port = win.dot(w)
        cw_total = float((1.0 + port).prod() - 1.0)
        bh_total = float((w * asset_total).sum())
        rows[name] = {
            "start": start,
            "end": end,
            "n_days": int(len(win)),
            "constant_weight_return": cw_total,
            "buy_and_hold_return": bh_total,
            "max_drawdown": _max_drawdown_from_returns(port),
            "value_change": cw_total * initial_capital,
        }
        asset_rows[name] = asset_total
    cols = [
        "start", "end", "n_days", "constant_weight_return",
        "buy_and_hold_return", "max_drawdown", "value_change",
    ]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=cols) if rows else pd.DataFrame(columns=cols)
    table.index.name = "scenario"
    assets_df = pd.DataFrame.from_dict(asset_rows, orient="index") if asset_rows else pd.DataFrame(columns=list(asset_returns.columns))
    assets_df.index.name = "scenario"
    return table, assets_df


def _empirical_worst_table(
    port_ret: pd.Series, horizons: list[int], caveats: list[str]
) -> pd.DataFrame:
    rows: dict[int, dict[str, Any]] = {}
    arr_log = np.log1p(port_ret.to_numpy(dtype="float64"))
    csum = np.concatenate([[0.0], np.cumsum(arr_log)])
    for h in horizons:
        if h > len(port_ret):
            caveats.append(f"Horizon {h} exceeds the {len(port_ret)} available returns and was skipped.")
            continue
        window_logs = csum[h:] - csum[:-h]
        i = int(np.argmin(window_logs))
        rows[h] = {
            "worst_return": float(np.expm1(window_logs[i])),
            "window_end": port_ret.index[i + h - 1],
        }
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["worst_return", "window_end"]) if rows else pd.DataFrame(columns=["worst_return", "window_end"])
    out.index.name = "horizon_days"
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_stress_tests(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    market_returns: pd.Series,
    initial_capital: float = 10_000.0,
    market_shocks: Any = config.STRESS_MARKET_SHOCKS,
    vol_multipliers: Any = config.STRESS_VOL_MULTIPLIERS,
    scenarios: Mapping[str, tuple[Any, Any]] | None = None,
    horizons: Any = config.STRESS_EMPIRICAL_HORIZONS,
    confidence: float = config.VAR_CONFIDENCE,
) -> StressTestResult:
    """Run market-shock, volatility-shock, historical-replay and worst-window stress tests.

    Args:
        asset_returns: Daily simple returns, one column per asset (must contain every
            weighted asset). Extra columns are ignored for the portfolio.
        weights: Long-only weights summing to 1 (validated, never renormalised).
        market_returns: Daily simple returns of the market factor (for example SPY).
        initial_capital: Portfolio value used for value-change figures (finite, > 0).
        market_shocks: Market returns ``m`` in ``(-1, 1)``.
        vol_multipliers: Volatility multipliers ``k > 0`` (``1.0`` baseline is always added).
        scenarios: Mapping ``name -> (start, end)``; defaults to
            ``config.STRESS_HISTORICAL_SCENARIOS``. Pass ``{}`` to skip.
        horizons: Window lengths in trading days for the empirical worst windows.
        confidence: VaR/CVaR confidence level.

    Returns:
        :class:`StressTestResult`.

    Raises:
        ValueError: On any invalid input. Inputs are never mutated.
    """
    if isinstance(initial_capital, bool) or not math.isfinite(float(initial_capital)) or float(initial_capital) <= 0.0:
        raise ValueError(f"initial_capital must be a finite positive number, got {initial_capital!r}.")
    v0 = float(initial_capital)

    _validate_return_frame(asset_returns)
    weights_map, assets = normalize_weights_input(weights)
    w = validate_weights(weights_map, assets)
    missing = [a for a in assets if a not in asset_returns.columns]
    if missing:
        raise ValueError(f"Weighted asset(s) missing from asset_returns: {missing}.")

    shocks = _validate_shocks(market_shocks)
    mults = _validate_multipliers(vol_multipliers)
    hors = _validate_horizons(horizons)
    scen = dict(config.STRESS_HISTORICAL_SCENARIOS if scenarios is None else scenarios)

    held = asset_returns[assets]
    caveats: list[str] = []

    beta_tbl = estimate_betas(held, market_returns)
    n_obs = int(beta_tbl["n_obs"].iloc[0])
    if n_obs < config.MIN_OBSERVATIONS_RISK:
        caveats.append(
            f"Betas estimated from only {n_obs} observations (< {config.MIN_OBSERVATIONS_RISK}); "
            "treat them as unreliable."
        )
    betas = beta_tbl["beta"]
    beta_tbl.insert(0, "weight", w.reindex(beta_tbl.index))
    beta_tbl["beta_contribution"] = beta_tbl["weight"] * beta_tbl["beta"]
    portfolio_beta = float(beta_tbl["beta_contribution"].sum())

    shock_tbl, contrib_tbl = _market_shock_tables(w, betas, shocks, v0)
    if shock_tbl["floor_binding"].any():
        caveats.append(
            "For the largest shocks at least one asset hit the -100% floor in the linear beta "
            "model; the linear approximation is not reliable that far from the sample."
        )
    low_r2 = beta_tbl.index[(beta_tbl["r_squared"] < 0.3) & (beta_tbl["weight"] > 0)].tolist()
    if low_r2:
        caveats.append(
            f"Low R-squared (< 0.30) for {low_r2}: the market explains little of their variance, "
            "so the beta shock understates idiosyncratic risk."
        )

    port_ret = held.dot(w)
    port_ret.name = "portfolio_return"
    vol_tbl = _vol_shock_table(port_ret, mults, confidence, caveats)

    hist_tbl, hist_assets = _historical_scenario_tables(held, w, scen, v0, caveats)
    worst_tbl = _empirical_worst_table(port_ret, hors, caveats)

    params = {
        "initial_capital": v0,
        "market_shocks": shocks,
        "vol_multipliers": [1.0] + [k for k in mults if k != 1.0],
        "horizons": hors,
        "confidence": float(confidence),
        "n_observations": int(len(held)),
        "beta_observations": n_obs,
        "weights": {str(k): float(v) for k, v in w.items()},
    }
    return StressTestResult(
        portfolio_beta=portfolio_beta,
        betas=beta_tbl,
        market_shocks=shock_tbl,
        market_shock_contributions=contrib_tbl,
        vol_shocks=vol_tbl,
        historical_scenarios=hist_tbl,
        scenario_asset_returns=hist_assets,
        empirical_worst=worst_tbl,
        params=params,
        warnings=caveats,
    )


def run_stress_tests_from_prices(
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    market_ticker: str = config.STRESS_MARKET_TICKER,
    **kwargs: Any,
) -> StressTestResult:
    """Convenience wrapper: build simple returns from cleaned prices and run the stress tests.

    The market series is ``prices[market_ticker]`` even when that ticker carries zero weight.
    """
    from core.returns import simple_returns  # local import keeps module import light

    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame.")
    if market_ticker not in prices.columns:
        raise ValueError(
            f"Market ticker {market_ticker!r} not found in prices columns {list(prices.columns)}."
        )
    rets = simple_returns(prices, drop_first=True)
    return run_stress_tests(
        asset_returns=rets,
        weights=weights,
        market_returns=rets[market_ticker],
        **kwargs,
    )


def run_stress_tests_for_portfolio(
    portfolio: PortfolioResult,
    market_returns: pd.Series,
    **kwargs: Any,
) -> StressTestResult:
    """Run stress tests on a :class:`PortfolioResult` using its weights and asset returns.

    ``initial_capital`` defaults to the portfolio's own starting value. For a
    buy-and-hold portfolio the weights are the initial allocation (a snapshot).
    """
    kwargs.setdefault("initial_capital", portfolio.initial_capital)
    return run_stress_tests(
        asset_returns=portfolio.asset_returns,
        weights=portfolio.weights,
        market_returns=market_returns,
        **kwargs,
    )
