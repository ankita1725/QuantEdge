"""1-day historical Value at Risk (VaR) and Conditional VaR (CVaR).

Conventions (``docs/methodology.md`` Section 7):
  - Quantile method: ``np.quantile(returns, 1 - confidence, method="linear")``.
  - Reported as **positive loss fractions** (not clipped: a negative VaR means
    there is no loss at that quantile — i.e., even the tail quantile is a gain).
  - Emits a ``UserWarning`` when ``N < config.MIN_OBSERVATIONS_RISK`` (252).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

import config
from risk import _validate_numeric_series


def _validate_confidence(confidence: float) -> float:
    """Ensure confidence level lies strictly inside (0, 1)."""
    if isinstance(confidence, bool):
        raise ValueError(f"confidence must be a float in (0, 1), got bool ({confidence!r}).")
    try:
        conf = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence must be numeric, got {confidence!r}.") from exc
    if not math.isfinite(conf) or not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must satisfy 0 < confidence < 1, got {confidence!r}.")
    return conf


def _warn_if_short_sample(n_obs: int, metric_name: str) -> None:
    """Emit a UserWarning when observation count is below MIN_OBSERVATIONS_RISK."""
    if n_obs < config.MIN_OBSERVATIONS_RISK:
        warnings.warn(
            f"{metric_name} computed with only {n_obs} observation(s), below "
            f"MIN_OBSERVATIONS_RISK={config.MIN_OBSERVATIONS_RISK}; tail estimate "
            "may be unreliable.",
            UserWarning,
            stacklevel=3,
        )


def historical_var(
    returns: pd.Series,
    confidence: float = config.VAR_CONFIDENCE,
) -> float:
    """Compute 1-day historical Value at Risk (VaR) as a positive loss fraction.

    Formula:
        $$q = \\text{quantile}(R, 1 - \\alpha, \\text{method}=\"\\text{linear}\"), \\quad \\text{VaR}_\\alpha = -q$$

    Not clipped at zero: a **negative** VaR indicates that even the
    ``(1 - confidence)`` quantile return is positive (no loss at that level).

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        confidence: Confidence level $\\alpha \\in (0, 1)$
            (defaults to ``config.VAR_CONFIDENCE`` = 0.95).

    Returns:
        1-day historical VaR as a loss fraction (unclipped).
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    conf = _validate_confidence(confidence)
    _warn_if_short_sample(len(s), "historical_var")

    arr = s.to_numpy(dtype="float64")
    q = float(np.quantile(arr, 1.0 - conf, method="linear"))
    return -q


def historical_cvar(
    returns: pd.Series,
    confidence: float = config.VAR_CONFIDENCE,
) -> float:
    """Compute 1-day historical Conditional VaR (Expected Shortfall).

    Formula:
        $$\\text{CVaR}_\\alpha = -\\text{mean}\\left(R[R \\le q]\\right), \\quad q = \\text{quantile}(R, 1 - \\alpha, \\text{method}=\"\\text{linear}\")$$

    The tail set ``R[R <= q]`` is never empty because ``min(R) <= q``. Always
    satisfies ``CVaR >= VaR``.

    Args:
        returns: Daily simple returns Series (non-empty, finite).
        confidence: Confidence level $\\alpha \\in (0, 1)$
            (defaults to ``config.VAR_CONFIDENCE`` = 0.95).

    Returns:
        1-day historical CVaR as a loss fraction (unclipped).
    """
    s = _validate_numeric_series(returns, name="returns", min_length=1)
    conf = _validate_confidence(confidence)
    _warn_if_short_sample(len(s), "historical_cvar")

    arr = s.to_numpy(dtype="float64")
    q = float(np.quantile(arr, 1.0 - conf, method="linear"))
    tail = arr[arr <= q]
    return -float(np.mean(tail))
