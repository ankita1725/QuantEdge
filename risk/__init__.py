"""Risk analytics package for QuantEdge (Phase 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_numeric_series(
    series: pd.Series,
    name: str = "returns",
    min_length: int = 1,
    strictly_positive: bool = False,
) -> pd.Series:
    """Validate that input is a finite, non-empty numeric pandas Series.

    Never fills NaNs and never mutates the caller's Series.
    """
    if not isinstance(series, pd.Series):
        raise ValueError(
            f"{name} must be a pandas Series, got {type(series).__name__}."
        )
    if len(series) == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{name} must have a numeric dtype, got {series.dtype}.")

    arr = series.to_numpy(dtype="float64")
    if np.isnan(arr).any():
        raise ValueError(
            f"{name} contains NaN value(s); clean or drop missing data first."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains infinite value(s).")
    if strictly_positive and (arr <= 0.0).any():
        raise ValueError(f"{name} must be strictly positive (found value <= 0).")
    if len(series) < min_length:
        raise ValueError(
            f"{name} requires at least {min_length} observation(s); got {len(series)}."
        )
    return series
