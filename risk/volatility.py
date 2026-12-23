"""Volatility metrics following locked QuantEdge conventions.

Conventions (``docs/methodology.md`` Section 4):
  - Sample standard deviation (``ddof=1``) scaled by ``sqrt(TRADING_DAYS)``.
  - Rolling volatility uses trailing windows only (no look-ahead).
"""

from __future__ import annotations

import math

import pandas as pd

import config
from risk import _validate_numeric_series


def annualised_volatility(
    returns: pd.Series,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute annualised volatility of simple daily returns.

    Formula:
        $$\\sigma_{\\text{ann}} = \\text{std}(R, \\text{ddof}=1) \\times \\sqrt{\\text{TRADING\\_DAYS}}$$

    Args:
        returns: Daily simple returns Series (at least 2 finite observations).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Annualised volatility as a decimal fraction.

    Raises:
        ValueError: If input is invalid, contains NaN/inf, or has fewer than 2 rows.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    return float(s.std(ddof=1) * math.sqrt(trading_days))


def rolling_volatility(
    returns: pd.Series,
    window: int = 21,
    annualise: bool = True,
    trading_days: int = config.TRADING_DAYS,
) -> pd.Series:
    """Compute trailing rolling volatility of simple daily returns.

    Formula:
        $$\\sigma_{t}(W) = \\text{std}(R_{t-W+1:t}, \\text{ddof}=1) \\times (\\sqrt{252}\\text{ if annualise else }1)$$

    Uses a strictly trailing window with ``min_periods=window``, so the first
    ``window - 1`` entries are ``NaN``.

    Args:
        returns: Daily simple returns Series (finite, non-empty).
        window: Trailing window length in observations (must be integer >= 2).
        annualise: If ``True`` (default), scale by ``sqrt(trading_days)``.
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Series of rolling volatility values aligned to ``returns.index``.

    Raises:
        ValueError: If input is invalid, contains NaN/inf, or ``window < 2``.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError(f"window must be an integer >= 2, got {window!r}.")

    vol = s.rolling(window=window, min_periods=window).std(ddof=1)
    if annualise:
        vol = vol * math.sqrt(trading_days)
    vol.name = returns.name or "rolling_volatility"
    return vol
