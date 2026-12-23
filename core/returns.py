"""Return calculation utilities following locked QuantEdge conventions.

Conventions (``docs/methodology.md`` Section 2):
  - Simple returns are used for ALL portfolio aggregation, risk metrics, and
    backtests.
  - Log returns are provided ONLY for single-asset statistics and Monte Carlo
    calibration. Log returns are NEVER summed across assets.
  - Missing returns are NEVER filled with 0.
"""

from __future__ import annotations

from typing import Literal, Sequence, TypeVar

import numpy as np
import pandas as pd

FrameOrSeries = TypeVar("FrameOrSeries", pd.DataFrame, pd.Series)


def _check_positive_prices(prices: pd.DataFrame | pd.Series) -> None:
    """Raise ValueError if any non-missing price is zero or negative."""
    if isinstance(prices, pd.DataFrame):
        bad = (prices <= 0).any()
        bad_cols = [str(c) for c in bad.index[bad]]
        if bad_cols:
            raise ValueError(
                f"Prices must be strictly positive to compute returns. "
                f"Non-positive values found in: {bad_cols}."
            )
    else:
        if (prices <= 0).any():
            raise ValueError(
                "Prices must be strictly positive to compute returns. "
                "Found zero or negative price value(s)."
            )


def simple_returns(
    prices: FrameOrSeries,
    drop_first: bool = True,
) -> FrameOrSeries:
    """Compute simple periodic returns without zero-filling missing values.

    Formula:
        $$R_t = \\frac{P_t}{P_{t-1}} - 1$$

    Args:
        prices: Strictly positive price Series or DataFrame (indexed by Date).
        drop_first: If ``True`` (default), drop the leading row (which is all
            ``NaN`` by construction).

    Returns:
        Simple returns matching the type and column structure of ``prices``.

    Raises:
        ValueError: If any non-missing price is ``<= 0``.
    """
    _check_positive_prices(prices)
    ret = prices.pct_change(fill_method=None)
    if drop_first and len(ret) > 0:
        ret = ret.iloc[1:]
    return ret  # type: ignore[return-value]


def log_returns(
    prices: FrameOrSeries,
    drop_first: bool = True,
) -> FrameOrSeries:
    """Compute continuously compounded (log) returns.

    Formula:
        $$r_t = \\ln\\left(\\frac{P_t}{P_{t-1}}\\right) = \\ln(1 + R_t)$$

    Note:
        Per ``docs/methodology.md`` Section 2, log returns are provided **only**
        for single-asset statistics and Monte Carlo calibration. **Never** sum
        log returns across assets for portfolio return aggregation.

    Args:
        prices: Strictly positive price Series or DataFrame (indexed by Date).
        drop_first: If ``True`` (default), drop the leading row (all ``NaN``).

    Returns:
        Log returns matching the type and column structure of ``prices``.

    Raises:
        ValueError: If any non-missing price is ``<= 0``.
    """
    _check_positive_prices(prices)
    ratio = prices / prices.shift(1)
    ret = np.log(ratio)
    if drop_first and len(ret) > 0:
        ret = ret.iloc[1:]
    return ret  # type: ignore[return-value]


def cumulative_returns(returns: FrameOrSeries) -> FrameOrSeries:
    """Compute cumulative compounded simple return from a return sequence.

    Formula:
        $$CR_t = \\prod_{s=1}^{t} (1 + R_s) - 1$$

    Args:
        returns: Simple periodic returns (Series or DataFrame).

    Returns:
        Cumulative simple returns starting from the first observation.
        Values represent total fractional gain/loss (e.g., ``0.15`` = +15%).
    """
    return (1.0 + returns).cumprod() - 1.0  # type: ignore[return-value]


def align_returns(
    prices: pd.DataFrame,
    assets: Sequence[str] | None = None,
    method: Literal["simple", "log"] = "simple",
) -> pd.DataFrame:
    """Select assets, compute returns, and drop any rows with missing values.

    Formula:
        Applies :func:`simple_returns` ($R_t = P_t / P_{t-1} - 1$) by default,
        or :func:`log_returns` ($r_t = \\ln(P_t / P_{t-1})$) when
        ``method="log"``, then keeps only dates where **all** selected assets
        have valid (non-NaN) returns.

    Args:
        prices: Wide-format price DataFrame indexed by Date.
        assets: Optional sequence of asset columns to select. If ``None``, all
            columns are used.
        method: Return definition: ``"simple"`` (default) or ``"log"``.

    Returns:
        Aligned DataFrame of returns with no ``NaN`` rows. Never mutates input.

    Raises:
        ValueError: If any requested asset is missing, ``method`` is invalid,
            or any non-missing price is ``<= 0``.
    """
    if method not in ("simple", "log"):
        raise ValueError(f"method must be 'simple' or 'log', got {method!r}.")

    if assets is not None:
        asset_list = list(assets)
        missing = [a for a in asset_list if a not in prices.columns]
        if missing:
            raise ValueError(f"Requested asset column(s) not found: {missing}.")
        selected = prices[asset_list].copy()
    else:
        selected = prices.copy()

    ret = (
        simple_returns(selected, drop_first=True)
        if method == "simple"
        else log_returns(selected, drop_first=True)
    )
    return ret.dropna(how="any")
