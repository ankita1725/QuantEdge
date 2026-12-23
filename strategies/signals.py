"""Signal generation primitives (strictly trailing, no look-ahead bias).

Conventions (``docs/methodology.md`` Section 8):
  - ``SMA_n,t = mean(P_{t-n+1..t})`` via ``rolling(n, min_periods=n)``.
  - State-based long/flat signal: ``1.0`` if ``SMA_short > SMA_long`` (strictly
    greater), ``0.0`` otherwise (including ties), ``NaN`` while either SMA is
    undefined.
  - Positions are lagged signals: ``pos_t = signal_{t - execution_lag}`` with
    ``NaN`` filled as ``0.0`` (flat) and ``execution_lag`` in ``{1, 2}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a strict integer >= 1 (rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return value


def _validate_window_pair(short: int, long: int) -> tuple[int, int]:
    """Validate integer window pair satisfying ``1 <= short < long``."""
    s = _validate_positive_int(short, "short")
    lg = _validate_positive_int(long, "long")
    if s >= lg:
        raise ValueError(f"short window ({s}) must be strictly less than long window ({lg}).")
    return s, lg


def _validate_execution_lag(execution_lag: int) -> int:
    """Validate that ``execution_lag`` is strictly integer 1 or 2."""
    if isinstance(execution_lag, bool) or not isinstance(execution_lag, int) or execution_lag not in (1, 2):
        raise ValueError(
            f"execution_lag must be integer 1 or 2, got {execution_lag!r}."
        )
    return execution_lag


def validate_prices_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Ensure prices is a non-empty numeric DataFrame with no NaNs and > 0 values."""
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame.")
    non_numeric = [
        str(c) for c in prices.columns
        if not pd.api.types.is_numeric_dtype(prices[c].dtype) or pd.api.types.is_bool_dtype(prices[c].dtype)
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric price column(s): {non_numeric}.")
    arr = prices.to_numpy(dtype="float64")
    if np.isnan(arr).any():
        raise ValueError(
            "prices contains NaN values; clean prices with core.preprocessing.clean_prices() first."
        )
    if not np.isfinite(arr).all():
        raise ValueError("prices contains infinite values.")
    if (arr <= 0.0).any():
        raise ValueError("prices must be strictly positive (found value <= 0).")
    return prices


def sma(prices: pd.DataFrame, n: int) -> pd.DataFrame:
    """Compute trailing Simple Moving Average over window ``n``.

    Formula:
        $$\\text{SMA}_{n,t} = \\frac{1}{n} \\sum_{k=0}^{n-1} P_{t-k}$$

    Uses ``rolling(n, min_periods=n)``, so the first ``n - 1`` rows are ``NaN``.
    Complexity: $O(T \\cdot A)$ time and memory.

    Args:
        prices: Cleaned strictly positive price DataFrame.
        n: Trailing window length (integer >= 1).

    Returns:
        DataFrame of trailing simple moving averages aligned to ``prices``.
    """
    validate_prices_frame(prices)
    window = _validate_positive_int(n, "n")
    return prices.rolling(window=window, min_periods=window).mean()


def crossover_signal(
    prices: pd.DataFrame,
    short: int = 20,
    long: int = 50,
) -> pd.DataFrame:
    """Compute state-based long/flat moving-average crossover signals.

    Formula:
        $$\\text{signal}_t = \\begin{cases}
          \\text{NaN} & \\text{if SMA}_{\\text{short},t} \\text{ or SMA}_{\\text{long},t} \\text{ is NaN} \\\\
          1 & \\text{if SMA}_{\\text{short},t} > \\text{SMA}_{\\text{long},t} \\\\
          0 & \\text{otherwise (including ties)}
        \\end{cases}$$

    Args:
        prices: Cleaned strictly positive price DataFrame.
        short: Short SMA window (integer, ``1 <= short < long``).
        long: Long SMA window (integer, ``short < long``).

    Returns:
        Float DataFrame of ``{0.0, 1.0, NaN}`` values aligned to ``prices``.
    """
    validate_prices_frame(prices)
    short_w, long_w = _validate_window_pair(short, long)

    sma_short = sma(prices, short_w)
    sma_long = sma(prices, long_w)
    undefined = sma_short.isna() | sma_long.isna()

    sig = (sma_short > sma_long).astype("float64")
    sig = sig.mask(undefined, np.nan)
    return sig


def signals_to_positions(
    signal: pd.DataFrame,
    execution_lag: int = 1,
) -> pd.DataFrame:
    """Lag signals into executable positions with ``NaN`` treated as ``0`` (flat).

    Formula:
        $$\\text{pos}_t = \\text{fillna}(\\text{signal}_{t - \\text{execution\\_lag}}, 0)$$

    Lag semantics:
      - ``execution_lag = 1`` (optimistic standard): signal observed at close
        ``t - 1`` is held across return day ``t``.
      - ``execution_lag = 2`` (conservative): signal observed at close ``t - 2``
        is held across return day ``t`` (fill at the following close).

    Args:
        signal: DataFrame of ``{0, 1, NaN}`` state signals.
        execution_lag: Integer lag in ``{1, 2}`` (default ``1``).

    Returns:
        DataFrame of ``{0.0, 1.0}`` positions aligned to ``signal``.
    """
    if not isinstance(signal, pd.DataFrame) or signal.empty:
        raise ValueError("signal must be a non-empty pandas DataFrame.")
    lag = _validate_execution_lag(execution_lag)
    return signal.shift(lag).fillna(0.0).astype("float64")
