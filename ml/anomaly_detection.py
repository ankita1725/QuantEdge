"""Isolation Forest anomaly detection on trailing-window portfolio features.

Conventions (``docs/methodology.md`` Section 10):
  - Every feature at date ``t`` uses only returns dated ``<= t`` (trailing windows,
    never centred or forward-looking). With window ``W``:
      * ``return``         : ``R_t``
      * ``zscore``         : ``(R_t - mean(R_{t-W..t-1})) / std(R_{t-W..t-1})`` (``ddof=1``,
                             prior window excludes ``t``; clipped to ``+-ANOMALY_Z_CLIP``)
      * ``rolling_vol``    : ``std(R_{t-W+1..t}, ddof=1)``
      * ``rolling_return`` : ``prod(1 + R_{t-W+1..t}) - 1``
      * ``drawdown``       : ``L_t / max(L_{t-W..t}) - 1`` with ``L`` the cumulative growth of
                             the returns (base level 1 immediately before the window)
  - The first ``W`` observations have incomplete windows and are dropped (reported).
  - Features are standardised with ``StandardScaler`` and fed to ``IsolationForest`` with a
    fixed ``random_state``. ``anomaly_score = -score_samples`` (higher = more unusual).
  - The model is fitted on dates ``<= fit_end`` (all dates when ``fit_end`` is ``None``) and
    scores every date. With ``fit_end=None`` the fit is in-sample: the score at ``t`` depends on
    the distribution of later data, so flags are descriptive, not a tradable signal.
  - ``contamination`` fixes the share of training rows flagged *by construction*.

Descriptive flags of statistically unusual observations, not predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config
from portfolio.portfolio_manager import PortfolioResult
from risk import _validate_numeric_series

DISCLAIMER: str = "Descriptive flags of statistically unusual observations, not predictions."
FEATURE_COLUMNS: tuple[str, ...] = (
    "return", "zscore", "rolling_vol", "rolling_return", "drawdown",
)
MIN_WINDOW: int = 5


@dataclass
class AnomalyResult:
    """Output container returned by :func:`detect_anomalies`.

    Attributes:
        features: Raw (unscaled) trailing-window features, one row per scored date.
        scores: ``anomaly_score`` per date (higher = more unusual).
        is_anomaly: Boolean flags (``IsolationForest.predict == -1``).
        flagged: Flagged dates sorted by descending score, with ``return``, ``zscore``,
            ``rolling_vol``, ``drawdown`` and ``anomaly_score``.
        params: Parameters used (including ``n_dropped`` burn-in rows).
        warnings: Human-readable caveats.
        disclaimer: Always the module's descriptive-only statement.
    """

    features: pd.DataFrame
    scores: pd.Series
    is_anomaly: pd.Series
    flagged: pd.DataFrame
    params: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER


def _validate_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return int(value)


def _validate_returns(returns: pd.Series) -> pd.Series:
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    if not s.index.is_monotonic_increasing or not s.index.is_unique:
        raise ValueError("returns index must be strictly increasing and unique.")
    if (s.to_numpy(dtype="float64") <= -1.0).any():
        raise ValueError("returns contains a value <= -100%.")
    return s


def build_anomaly_features(
    returns: pd.Series,
    window: int = config.ANOMALY_WINDOW,
) -> pd.DataFrame:
    """Compute trailing-window features for every date (``NaN`` while a window is incomplete).

    The input is never mutated. The returned frame has the columns in
    :data:`FEATURE_COLUMNS` and the same index as ``returns``.
    """
    s = _validate_returns(returns)
    w = _validate_int(window, "window", MIN_WINDOW)

    r = s.astype("float64")
    prior = r.shift(1).rolling(w)
    prior_mean, prior_std = prior.mean(), prior.std(ddof=1)
    denom = prior_std.clip(lower=config.ZERO_VOLATILITY_TOLERANCE)
    z = ((r - prior_mean) / denom).clip(-config.ANOMALY_Z_CLIP, config.ANOMALY_Z_CLIP)
    z[prior_std.isna()] = np.nan

    log_growth = np.log1p(r)
    rolling_return = np.expm1(log_growth.rolling(w).sum())

    levels = np.exp(np.concatenate([[0.0], np.cumsum(log_growth.to_numpy())]))
    lvl = pd.Series(levels)
    roll_max = lvl.rolling(w + 1).max()
    dd = (lvl / roll_max - 1.0).iloc[1:]
    dd.index = r.index

    feats = pd.DataFrame(
        {
            "return": r,
            "zscore": z,
            "rolling_vol": r.rolling(w).std(ddof=1),
            "rolling_return": rolling_return,
            "drawdown": dd,
        },
        index=r.index,
    )
    return feats[list(FEATURE_COLUMNS)]


def detect_anomalies(
    returns: pd.Series,
    window: int = config.ANOMALY_WINDOW,
    contamination: float = config.ANOMALY_CONTAMINATION,
    n_estimators: int = config.ANOMALY_N_ESTIMATORS,
    random_state: int = config.ANOMALY_RANDOM_STATE,
    fit_end: Any = None,
) -> AnomalyResult:
    """Flag statistically unusual days with an Isolation Forest on trailing-window features.

    Args:
        returns: Daily simple returns (finite, strictly increasing unique index).
        window: Trailing window ``W`` in trading days (>= 5).
        contamination: Share of fitted rows flagged by construction, in ``(0, 0.5]``.
        n_estimators: Number of trees (>= 10).
        random_state: Integer seed (the global NumPy RNG is never touched).
        fit_end: Optional last date used to fit the scaler and forest; later dates are
            scored out-of-sample. ``None`` fits on every scored date (in-sample).

    Returns:
        :class:`AnomalyResult`.

    Raises:
        ValueError: On invalid inputs or too few feature rows
            (``config.MIN_OBSERVATIONS_ANOMALY`` required for the fit).
    """
    s = _validate_returns(returns)
    w = _validate_int(window, "window", MIN_WINDOW)
    n_est = _validate_int(n_estimators, "n_estimators", 10)
    seed = _validate_int(random_state, "random_state", 0)
    if isinstance(contamination, bool) or not isinstance(contamination, (int, float, np.floating, np.integer)):
        raise ValueError(f"contamination must be a float in (0, 0.5], got {contamination!r}.")
    cont = float(contamination)
    if not math.isfinite(cont) or cont <= 0.0 or cont > 0.5:
        raise ValueError(f"contamination must be in (0, 0.5], got {contamination!r}.")

    feats_all = build_anomaly_features(s, window=w)
    feats = feats_all.dropna()
    n_dropped = int(len(feats_all) - len(feats))
    caveats: list[str] = []

    if len(feats) < config.MIN_OBSERVATIONS_ANOMALY:
        raise ValueError(
            f"At least {config.MIN_OBSERVATIONS_ANOMALY} feature rows are required after the "
            f"{n_dropped}-row burn-in; got {len(feats)}."
        )

    if fit_end is None:
        train_mask = np.ones(len(feats), dtype=bool)
        fit_end_label = None
    else:
        try:
            cutoff = pd.Timestamp(fit_end)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"fit_end {fit_end!r} is not a valid date.") from exc
        train_mask = np.asarray(feats.index <= cutoff)
        if int(train_mask.sum()) < config.MIN_OBSERVATIONS_ANOMALY:
            raise ValueError(
                f"fit_end={cutoff.date()} leaves only {int(train_mask.sum())} training rows; "
                f"at least {config.MIN_OBSERVATIONS_ANOMALY} are required."
            )
        fit_end_label = feats.index[train_mask][-1]
        if train_mask.all():
            caveats.append("fit_end covers every scored date, so the fit is in-sample.")

    if fit_end is None:
        caveats.append(
            "Model fitted on the full sample: scores are in-sample and descriptive; "
            "they are not a signal that was available at the time."
        )
    expected_flags = int(round(cont * int(train_mask.sum())))
    caveats.append(
        f"contamination={cont:g} fixes the flagged share of the fitted rows by construction "
        f"(about {expected_flags} flags); the count is not evidence of how many true anomalies exist."
    )

    x = feats.to_numpy(dtype="float64")
    scaler = StandardScaler().fit(x[train_mask])
    var = np.asarray(scaler.var_, dtype="float64")
    degenerate = ~np.isfinite(var) | (var <= config.ZERO_VOLATILITY_TOLERANCE**2)
    if degenerate.any():
        bad = [FEATURE_COLUMNS[i] for i in np.flatnonzero(degenerate)]
        raise ValueError(
            f"Feature(s) {bad} have zero variance in the fitting window; cannot standardise."
        )
    xs = scaler.transform(x)

    forest = IsolationForest(
        n_estimators=n_est,
        contamination=cont,
        random_state=seed,
        n_jobs=1,
    ).fit(xs[train_mask])

    score = pd.Series(-forest.score_samples(xs), index=feats.index, name="anomaly_score")
    flags = pd.Series(forest.predict(xs) == -1, index=feats.index, name="is_anomaly")

    flagged = feats.loc[flags, ["return", "zscore", "rolling_vol", "drawdown"]].copy()
    flagged["anomaly_score"] = score[flags]
    flagged = flagged.sort_values("anomaly_score", ascending=False, kind="mergesort")
    flagged.index.name = feats.index.name

    params = {
        "window": w,
        "contamination": cont,
        "n_estimators": n_est,
        "random_state": seed,
        "fit_end": fit_end_label,
        "n_dropped": n_dropped,
        "n_scored": int(len(feats)),
        "n_fitted": int(train_mask.sum()),
        "n_flagged": int(flags.sum()),
        "features": list(FEATURE_COLUMNS),
    }
    return AnomalyResult(
        features=feats,
        scores=score,
        is_anomaly=flags,
        flagged=flagged,
        params=params,
        warnings=caveats,
    )


def detect_anomalies_for_portfolio(portfolio: PortfolioResult, **kwargs: Any) -> AnomalyResult:
    """Run :func:`detect_anomalies` on a portfolio's daily simple returns."""
    return detect_anomalies(portfolio.portfolio_returns, **kwargs)
