"""Drawdown analytics and Calmar ratio calculations.

Conventions (``docs/methodology.md`` Sections 6 and 13):
  - Computed on an equity curve **including** the starting value ``V0``.
  - ``DD_t = V_t / running_max(V) - 1`` (always ``<= 0``).
  - ``MDD = min(DD_t)`` (``0.0`` if the equity curve never declines).
  - ``Calmar = CAGR / |MDD|`` (``NaN`` if ``MDD == 0``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

import config
from risk import _validate_numeric_series
from risk.sharpe import annualised_return_cagr


@dataclass
class DrawdownDetails:
    """Detailed summary of the maximum drawdown episode.

    Attributes:
        max_drawdown: Deepest peak-to-trough decline (``<= 0``).
        peak_date: Index label of the peak preceding the deepest trough.
        trough_date: Index label of the deepest trough.
        recovery_date: First index label after the trough where equity recovers
            to or above the peak value, or ``None`` if unrecovered.
        drawdown_length_periods: Number of periods from peak to trough.
        recovery_length_periods: Number of periods from trough to recovery, or
            ``None`` if unrecovered.
    """

    max_drawdown: float
    peak_date: Any
    trough_date: Any
    recovery_date: Any | None
    drawdown_length_periods: int
    recovery_length_periods: int | None


def _start_index_label(index: pd.Index) -> Any:
    """Construct a synthetic t0 label immediately preceding ``index[0]``."""
    first = index[0]
    if isinstance(index, pd.DatetimeIndex):
        return first - pd.Timedelta(days=1)
    if pd.api.types.is_integer_dtype(index.dtype):
        return first - 1
    return "start"


def equity_from_returns(
    returns: pd.Series,
    v0: float = 1.0,
    start_label: Any | None = None,
) -> pd.Series:
    """Build an equity curve (including starting value ``v0``) from simple returns.

    Formula:
        $$V_0 = v_0, \\quad V_t = v_0 \\prod_{s=1}^{t} (1 + R_s)$$

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        v0: Starting capital ``V0`` (must be finite and strictly positive).
        start_label: Optional explicit index label for the prepended ``V0`` row.
            When ``None``, a synthetic label immediately preceding
            ``returns.index[0]`` is generated.

    Returns:
        Equity curve Series of length ``len(returns) + 1`` with ``v0`` prepended.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    if isinstance(v0, bool) or not math.isfinite(float(v0)) or float(v0) <= 0.0:
        raise ValueError(f"v0 must be a finite positive number, got {v0!r}.")
    start_val = float(v0)

    growth = start_val * (1.0 + s).cumprod()
    if (growth <= 0.0).any():
        raise ValueError(
            "Equity curve reached zero or negative value (return <= -100%)."
        )
    resolved_start = _start_index_label(s.index) if start_label is None else start_label
    start_series = pd.Series([start_val], index=[resolved_start], dtype="float64")
    eq = pd.concat([start_series, growth])
    eq.index.name = s.index.name
    eq.name = "equity_curve"
    return eq


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Compute running drawdown series from an equity curve.

    Formula:
        $$\\text{DD}_t = \\frac{V_t}{\\max_{0 \\le s \\le t} V_s} - 1 \\le 0$$

    Args:
        equity: Strictly positive equity curve Series including ``V0``.

    Returns:
        Drawdown Series aligned to ``equity.index`` with all values ``<= 0``.
    """
    eq = _validate_numeric_series(
        equity, name="equity", min_length=1, strictly_positive=True
    )
    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    # Guard against negative zero (-0.0)
    dd = dd.where(dd != 0.0, 0.0)
    dd.name = "drawdown"
    return dd


def max_drawdown(equity: pd.Series) -> float:
    """Compute maximum drawdown (most negative value in the drawdown series).

    Formula:
        $$\\text{MDD} = \\min_t \\left(\\frac{V_t}{\\max_{0 \\le s \\le t} V_s} - 1\\right)$$

    Returns ``0.0`` if the equity curve never declines.

    Args:
        equity: Strictly positive equity curve Series including ``V0``.

    Returns:
        Maximum drawdown as a non-positive decimal fraction (in ``[-1, 0]``).
    """
    dd = drawdown_series(equity)
    mdd = float(dd.min())
    return 0.0 if mdd == 0.0 else mdd


def drawdown_details(equity: pd.Series) -> DrawdownDetails:
    """Compute maximum drawdown along with peak, trough, and recovery metadata.

    When the equity curve never declines (``MDD == 0.0``), ``peak_date``,
    ``trough_date``, and ``recovery_date`` all equal the first index label and
    both durations are ``0``.

    Args:
        equity: Strictly positive equity curve Series including ``V0``.

    Returns:
        :class:`DrawdownDetails` dataclass.
    """
    eq = _validate_numeric_series(
        equity, name="equity", min_length=1, strictly_positive=True
    )
    dd = drawdown_series(eq)
    mdd = float(dd.min())
    if mdd == 0.0:
        first_label = eq.index[0]
        return DrawdownDetails(
            max_drawdown=0.0,
            peak_date=first_label,
            trough_date=first_label,
            recovery_date=first_label,
            drawdown_length_periods=0,
            recovery_length_periods=0,
        )

    dd_vals = dd.to_numpy(dtype="float64")
    eq_vals = eq.to_numpy(dtype="float64")

    trough_pos = int(np.argmin(dd_vals))
    peak_val = float(np.max(eq_vals[: trough_pos + 1]))
    # Take the most recent peak at or before the trough
    peak_candidates = np.where(eq_vals[: trough_pos + 1] == peak_val)[0]
    peak_pos = int(peak_candidates[-1])

    recovery_date: Any | None = None
    recovery_len: int | None = None
    for pos in range(trough_pos + 1, len(eq_vals)):
        if eq_vals[pos] >= peak_val:
            recovery_date = eq.index[pos]
            recovery_len = pos - trough_pos
            break

    return DrawdownDetails(
        max_drawdown=mdd,
        peak_date=eq.index[peak_pos],
        trough_date=eq.index[trough_pos],
        recovery_date=recovery_date,
        drawdown_length_periods=trough_pos - peak_pos,
        recovery_length_periods=recovery_len,
    )


def calmar_ratio(
    equity: pd.Series,
    trading_days: int = config.TRADING_DAYS,
) -> float:
    """Compute Calmar ratio from an equity curve.

    Formula:
        $$\\text{Calmar} = \\frac{\\text{CAGR}}{|\\text{MDD}|}$$

    Returns ``NaN`` (never ``inf``) when ``MDD == 0``.

    Args:
        equity: Strictly positive equity curve Series including ``V0``
            (at least 2 finite observations).
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Calmar ratio, or ``NaN`` if there was no drawdown.
    """
    eq = _validate_numeric_series(
        equity, name="equity", min_length=2, strictly_positive=True
    )
    mdd = max_drawdown(eq)
    if mdd == 0.0:
        return float("nan")
    cagr = annualised_return_cagr(eq, trading_days=trading_days)
    return float(cagr / abs(mdd))
