"""Moving Average Crossover strategy definition."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.signals import (
    _validate_execution_lag,
    _validate_window_pair,
    crossover_signal,
    signals_to_positions,
    validate_prices_frame,
)


@dataclass(frozen=True)
class MovingAverageCrossover:
    """Long/flat dual Simple Moving Average crossover strategy.

    Attributes:
        short_window: Trailing short SMA window (default ``20``).
        long_window: Trailing long SMA window (default ``50``).
        execution_lag: Signal-to-position lag in ``{1, 2}`` (default ``1``;
            lag 1 is optimistic same-close execution, lag 2 is conservative
            next-close execution).
    """

    short_window: int = 20
    long_window: int = 50
    execution_lag: int = 1

    def __post_init__(self) -> None:
        _validate_window_pair(self.short_window, self.long_window)
        _validate_execution_lag(self.execution_lag)

    def generate_signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute unlagged state signals ``{0, 1, NaN}`` on ``prices``."""
        validate_prices_frame(prices)
        return crossover_signal(prices, short=self.short_window, long=self.long_window)

    def generate_positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute lagged executable positions ``{0.0, 1.0}`` on ``prices``.

        First ``long_window - 1`` signal rows are undefined; after lagging by
        ``execution_lag``, positions before index ``long_window + execution_lag - 1``
        are strictly flat (``0.0``).
        """
        signals = self.generate_signals(prices)
        return signals_to_positions(signals, execution_lag=self.execution_lag)
