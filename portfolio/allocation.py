"""Portfolio weight validation and allocation builders (long-only v1).

Follows ``docs/methodology.md`` Section 3:
  - All weights must be finite and non-negative (``w_i >= 0``).
  - Weights must sum to 1 within ``config.WEIGHT_SUM_TOLERANCE`` (``1e-8``).
  - Weights are **never** silently renormalised.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import pandas as pd

import config


def _validate_asset_list(assets: Sequence[str]) -> list[str]:
    """Ensure asset list is non-empty and contains no duplicates."""
    asset_list = list(assets)
    if not asset_list:
        raise ValueError("Asset list cannot be empty.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for asset in asset_list:
        if asset in seen:
            duplicates.append(asset)
        seen.add(asset)
    if duplicates:
        raise ValueError(
            f"Duplicate asset name(s) are not allowed: {list(dict.fromkeys(duplicates))}."
        )
    return asset_list


def _to_finite_float(asset: str, raw_value: object) -> float:
    """Convert a weight input to a finite Python float, rejecting booleans."""
    if isinstance(raw_value, bool):
        raise ValueError(
            f"Weight for asset '{asset}' must be a real number, got bool ({raw_value!r})."
        )
    try:
        val = float(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Weight for asset '{asset}' must be numeric, got {raw_value!r}."
        ) from exc

    if not math.isfinite(val):
        raise ValueError(
            f"Weight for asset '{asset}' must be finite (got {raw_value!r})."
        )
    return val


def validate_weights(
    weights: Mapping[str, float],
    assets: Sequence[str],
    tolerance: float = config.WEIGHT_SUM_TOLERANCE,
) -> pd.Series:
    """Validate long-only portfolio weights against an asset universe.

    Checks performed (never silently renormalises):
      1. ``assets`` is non-empty and contains no duplicates.
      2. Every asset in ``assets`` is present in ``weights``.
      3. No unknown/extra asset keys exist in ``weights``.
      4. Every weight is numeric, finite (not NaN/inf), and non-negative.
      5. ``abs(sum(weights) - 1.0) <= tolerance``.

    Args:
        weights: Mapping of ticker symbol to fractional weight (e.g. ``0.4``).
        assets: Ordered sequence of expected ticker symbols.
        tolerance: Maximum allowed deviation of weight sum from ``1.0``
            (defaults to ``config.WEIGHT_SUM_TOLERANCE`` = ``1e-8``).

    Returns:
        ``pd.Series`` of validated float64 weights ordered to match ``assets``.

    Raises:
        ValueError: If any validation constraint fails.
    """
    asset_list = _validate_asset_list(assets)

    if not isinstance(weights, Mapping):
        raise ValueError(
            f"weights must be a mapping of asset -> weight, got {type(weights).__name__}."
        )

    weight_keys = set(weights.keys())
    asset_set = set(asset_list)

    missing = [a for a in asset_list if a not in weight_keys]
    extra = [k for k in weights.keys() if k not in asset_set]
    if missing:
        raise ValueError(f"Missing weight(s) for asset(s): {missing}.")
    if extra:
        raise ValueError(f"Unknown asset(s) not in universe: {extra}.")

    values: dict[str, float] = {}
    for asset in asset_list:
        val = _to_finite_float(asset, weights[asset])
        if val < 0.0:
            raise ValueError(
                f"Negative weight not allowed (long-only v1): '{asset}' = {val}."
            )
        values[asset] = val

    total = sum(values.values())
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"Weights must sum to 1.0 within tolerance {tolerance:.1e}, "
            f"but got sum = {total:.10f} (deviation = {total - 1.0:+.10f}). "
            "Weights are never silently renormalised."
        )

    return pd.Series(
        [values[a] for a in asset_list],
        index=asset_list,
        dtype="float64",
        name="weight",
    )


def equal_weights(assets: Sequence[str]) -> pd.Series:
    """Create validated equal-weight allocations across ``assets``.

    Formula:
        $$w_i = \\frac{1}{K}$$
        where $K$ is the number of assets.

    Args:
        assets: Non-empty sequence of unique ticker symbols.

    Returns:
        Validated ``pd.Series`` of equal weights summing to ``1.0``.

    Raises:
        ValueError: If ``assets`` is empty or contains duplicates.
    """
    asset_list = _validate_asset_list(assets)
    w = 1.0 / len(asset_list)
    return validate_weights({a: w for a in asset_list}, asset_list)


def weights_from_percentages(
    percentages: Mapping[str, float],
    assets: Sequence[str] | None = None,
) -> pd.Series:
    """Convert percentage weights (e.g. ``40/35/25``) to fractions and validate.

    Args:
        percentages: Mapping of ticker symbol to percentage weight (0–100 scale).
        assets: Optional ordered asset universe to validate against. Defaults
            to the keys of ``percentages``.

    Returns:
        Validated ``pd.Series`` of fractional weights summing to ``1.0``.

    Raises:
        ValueError: If ``percentages`` is empty, has non-finite/non-numeric
            values, negative weights, asset mismatches, or does not sum to 100%.
    """
    if not isinstance(percentages, Mapping):
        raise ValueError(
            f"percentages must be a mapping, got {type(percentages).__name__}."
        )
    if not percentages:
        raise ValueError("Percentage weights mapping cannot be empty.")

    target_assets = list(percentages.keys()) if assets is None else _validate_asset_list(assets)

    fractions: dict[str, float] = {}
    for key, raw_val in percentages.items():
        val = _to_finite_float(key, raw_val)
        fractions[key] = val / 100.0

    return validate_weights(fractions, target_assets)
