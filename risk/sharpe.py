"""Sharpe ratio, Sortino ratio, downside deviation, and CAGR calculations.

Conventions (``docs/methodology.md`` Sections 4, 5, and 13):
  - Daily risk-free rate: ``r_f_daily = (1 + r_f_annual)^(1/252) - 1``.
  - Downside deviation is computed over **ALL** ``N`` observations (not only
    negative excess returns).
  - Sharpe / Sortino return ``NaN`` (never ``inf``) when the denominator is 0.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
from risk import _validate_numeric_series


def _validate_finite_scalar(value: float, name: str) -> float:
    """Validate that a scalar parameter is a finite non-boolean float."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool ({value!r}).")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def daily_risk_free(
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Convert an annual risk-free rate to an equivalent daily compounded rate.

    Formula:
        $$r_{f,\\text{daily}} = (1 + r_{f,\\text{annual}})^{1 / 252} - 1$$

    Args:
        rf_annual: Annualised risk-free rate (decimal fraction, must be > -1).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Equivalent daily risk-free rate.
    """
    rf = _validate_finite_scalar(rf_annual, "rf_annual")
    if rf <= -1.0:
        raise ValueError(f"rf_annual must be > -1.0, got {rf}.")
    return float((1.0 + rf) ** (1.0 / trading_days) - 1.0)


def sharpe_ratio(
    returns: pd.Series,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute annualised Sharpe ratio on simple daily returns.

    Formula:
        $$\\text{Sharpe} = \\frac{\\text{mean}(R - r_{f,d}) \\times 252}{\\text{std}(R - r_{f,d}, \\text{ddof}=1) \\times \\sqrt{252}}$$

    Returns ``NaN`` (never ``inf``) when the excess-return standard deviation is
    at or below ``config.ZERO_VOLATILITY_TOLERANCE`` (``1e-12``).

    Args:
        returns: Daily simple returns Series (at least 2 finite observations).
        rf_annual: Annual risk-free rate (defaults to ``config.RISK_FREE_RATE_ANNUAL``).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Annualised Sharpe ratio, or ``NaN`` when denominator is 0.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    rf_d = daily_risk_free(rf_annual, trading_days=trading_days)
    excess = s - rf_d
    std_excess = float(excess.std(ddof=1))
    if std_excess <= config.ZERO_VOLATILITY_TOLERANCE:
        return float("nan")
    num = float(excess.mean()) * trading_days
    den = std_excess * math.sqrt(trading_days)
    return float(num / den)


def downside_deviation(
    returns: pd.Series,
    mar_daily: float = 0.0,
) -> float:
    """Compute daily downside deviation over **all** ``N`` observations.

    Formula:
        $$\\text{DD}_{\\text{daily}} = \\sqrt{\\frac{1}{N} \\sum_{t=1}^{N} \\min(R_t - \\text{MAR}, 0)^2}$$

    Not annualised. Use :func:`annualised_downside_deviation` for annualised scale.

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        mar_daily: Minimum Acceptable Return per day (default ``0.0``).

    Returns:
        Daily downside deviation (non-negative float).
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    mar = _validate_finite_scalar(mar_daily, "mar_daily")
    shortfall = np.minimum(s.to_numpy(dtype="float64") - mar, 0.0)
    return float(np.sqrt(np.mean(shortfall ** 2)))


def annualised_downside_deviation(
    returns: pd.Series,
    mar_daily: float = 0.0,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute annualised downside deviation over **all** ``N`` observations.

    Formula:
        $$\\text{DD}_{\\text{ann}} = \\text{DD}_{\\text{daily}} \\times \\sqrt{252}$$

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        mar_daily: Minimum Acceptable Return per day (default ``0.0``).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Annualised downside deviation (non-negative float).
    """
    return float(downside_deviation(returns, mar_daily=mar_daily) * math.sqrt(trading_days))


def sortino_ratio(
    returns: pd.Series,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute annualised Sortino ratio with ``MAR = daily_risk_free(rf_annual)``.

    Formula:
        $$\\text{Sortino} = \\frac{\\text{mean}(R - r_{f,d}) \\times 252}{\\text{DD}_{\\text{daily}} \\times \\sqrt{252}}$$

    where $\\text{DD}_{\\text{daily}}$ is computed over **all** ``N`` observations.
    Returns ``NaN`` (never ``inf``) when downside deviation is at or below
    ``config.ZERO_VOLATILITY_TOLERANCE`` (``1e-12``).

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        rf_annual: Annual risk-free rate (defaults to ``config.RISK_FREE_RATE_ANNUAL``).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Annualised Sortino ratio, or ``NaN`` when downside deviation is 0.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    rf_d = daily_risk_free(rf_annual, trading_days=trading_days)
    dd_daily = downside_deviation(s, mar_daily=rf_d)
    if dd_daily <= config.ZERO_VOLATILITY_TOLERANCE:
        return float("nan")
    num = float((s - rf_d).mean()) * trading_days
    den = dd_daily * math.sqrt(trading_days)
    return float(num / den)


def annualised_return_cagr(
    equity_curve: pd.Series,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute Compound Annual Growth Rate (CAGR) from an equity curve.

    Formula:
        $$\\text{CAGR} = \\left(\\frac{V_{\\text{end}}}{V_{\\text{start}}}\\right)^{252 / N} - 1$$
        where $N = \\text{len}(\\text{equity\\_curve}) - 1$ is the number of
        daily return observations.

    Args:
        equity_curve: Strictly positive equity curve Series including ``V0``
            (at least 2 finite observations).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Annualised CAGR as a decimal fraction.
    """
    eq = _validate_numeric_series(
        equity_curve, name="equity_curve", min_length=2, strictly_positive=True
    )
    n_obs = len(eq) - 1
    ratio = float(eq.iloc[-1] / eq.iloc[0])
    return float((ratio ** (trading_days / n_obs)) - 1.0)
