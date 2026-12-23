"""Portfolio return engine, covariance/correlation analytics, and diagnostics.

Follows ``docs/methodology.md`` Sections 2, 3, 3b, 4, and 12:
  - Simple returns only for all portfolio aggregation.
  - Default mode: ``"constant_weight"`` (daily rebalanced: ``R_p,t = w · R_t``).
  - Alternative mode: ``"buy_and_hold"`` (fixed shares at ``t0``, drifting weights).
  - Rebalancing mode is always reported explicitly in outputs.
  - No daily transaction costs are applied here (handled in the backtester).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd

import config
from core.returns import simple_returns
from portfolio.allocation import validate_weights

RebalanceMode = Literal["constant_weight", "buy_and_hold"]
_VALID_MODES: tuple[str, ...] = ("constant_weight", "buy_and_hold")


@dataclass
class PortfolioResult:
    """Output container returned by :func:`compute_portfolio`.

    Attributes:
        mode: ``"constant_weight"`` or ``"buy_and_hold"``.
        weights: Initial (for buy-and-hold) or target (for constant-weight)
            allocations indexed by asset symbol.
        asset_returns: Daily simple returns DataFrame for the weighted assets.
        portfolio_returns: Daily simple portfolio returns Series.
        equity_curve: Portfolio value Series including ``V0 = initial_capital``
            at the first price date.
        initial_capital: Starting portfolio value ``V0``.
        assets: Ordered list of asset symbols held in the portfolio.
    """

    mode: str
    weights: pd.Series
    asset_returns: pd.DataFrame
    portfolio_returns: pd.Series
    equity_curve: pd.Series
    initial_capital: float
    assets: list[str]

    def describe(self) -> str:
        """Return a human-readable summary that always states the mode."""
        weights_str = ", ".join(f"{a}={self.weights[a]:.2%}" for a in self.assets)
        final_equity = float(self.equity_curve.iloc[-1])
        total_ret = final_equity / self.initial_capital - 1.0
        return (
            f"PortfolioResult(mode={self.mode!r}, "
            f"initial_capital={self.initial_capital:,.2f}, "
            f"final_equity={final_equity:,.2f}, "
            f"total_return={total_ret:+.2%}, "
            f"n_returns={len(self.portfolio_returns)}, "
            f"weights=[{weights_str}])"
        )


@dataclass
class CorrelationIntelligence:
    """Structured correlation and diversification summary (plain data only).

    Attributes:
        high_correlation_pairs: List of ``(asset_a, asset_b, correlation)``
            tuples with ``|correlation| >= threshold``, sorted descending by
            ``|correlation|``.
        threshold: Absolute correlation threshold used to flag pairs.
        average_pairwise_correlation: Mean of off-diagonal upper-triangle
            pairwise correlations (``NaN`` if fewer than 2 assets).
        diversification_ratio: Ratio ``(sum_i w_i * sigma_i) / sigma_p``.
        diversification_basis: Basis used for DR (``"weighted_cov"``,
            ``"equal_weight_cov"``, ``"weighted_corr"``, or
            ``"equal_weight_corr"``).
    """

    high_correlation_pairs: list[tuple[str, str, float]]
    threshold: float
    average_pairwise_correlation: float
    diversification_ratio: float
    diversification_basis: str


def normalize_weights_input(
    weights: Mapping[str, float] | pd.Series,
) -> tuple[dict[str, float], list[str]]:
    """Extract ordered asset list and mapping without silently overwriting duplicates."""
    if isinstance(weights, pd.Series):
        if weights.index.duplicated().any():
            dups = list(dict.fromkeys(weights.index[weights.index.duplicated()]))
            raise ValueError(f"Duplicate asset name(s) in weights Series: {dups}.")
        assets = [str(a) for a in weights.index]
        return {str(k): v for k, v in weights.items()}, assets

    if isinstance(weights, Mapping):
        assets = list(weights.keys())
        return dict(weights), assets

    raise ValueError(
        f"weights must be a Mapping or pandas Series, got {type(weights).__name__}."
    )


def compute_portfolio(
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    mode: RebalanceMode = "constant_weight",
    initial_capital: float = 10_000.0,
) -> PortfolioResult:
    """Compute portfolio simple returns and equity curve from cleaned prices.

    Formulas:
      - ``constant_weight`` (daily rebalanced):
        $$R_{p,t} = \\mathbf{w} \\cdot \\mathbf{R}_t, \\quad V_t = V_0 \\prod_{s=1}^{t} (1 + R_{p,s})$$
      - ``buy_and_hold`` (drifting weights, fixed shares from $t_0$):
        $$V_t = V_0 \\sum_i w_i \\frac{P_{i,t}}{P_{i,0}}, \\quad R_{p,t} = \\frac{V_t}{V_{t-1}} - 1$$

    Args:
        prices: Cleaned wide-format price DataFrame indexed by Date. Must
            contain no ``NaN`` values across the weighted assets (clean first
            with :func:`core.preprocessing.clean_prices`).
        weights: Long-only fractional weights (mapping or Series).
        mode: Rebalancing convention: ``"constant_weight"`` (default) or
            ``"buy_and_hold"``.
        initial_capital: Starting portfolio value ``V0`` (must be finite and > 0).

    Returns:
        :class:`PortfolioResult` with equity curve including ``V0`` at ``t0``.

    Raises:
        ValueError: On invalid mode, non-positive capital, invalid weights,
            missing assets, fewer than 2 price rows, or any ``NaN`` prices.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}.")

    if isinstance(initial_capital, bool) or not math.isfinite(float(initial_capital)) or float(initial_capital) <= 0.0:
        raise ValueError(
            f"initial_capital must be a finite positive number, got {initial_capital!r}."
        )
    v0 = float(initial_capital)

    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame.")

    weights_map, assets = normalize_weights_input(weights)
    w = validate_weights(weights_map, assets)

    missing_cols = [a for a in assets if a not in prices.columns]
    if missing_cols:
        raise ValueError(
            f"Weighted asset(s) missing from prices DataFrame: {missing_cols}."
        )

    selected = prices[assets].copy()
    if len(selected) < 2:
        raise ValueError(
            f"At least 2 price rows are required to compute portfolio returns; got {len(selected)}."
        )

    if selected.isna().any().any():
        na_cols = {str(c): int(selected[c].isna().sum()) for c in selected.columns if selected[c].isna().any()}
        raise ValueError(
            f"prices contains NaN values in weighted assets: {na_cols}. "
            "Clean and align prices with core.preprocessing.clean_prices() before calling compute_portfolio()."
        )

    asset_ret = simple_returns(selected, drop_first=True)

    if mode == "constant_weight":
        port_ret = asset_ret.dot(w)
        port_ret.name = "portfolio_return"
        growth = (1.0 + port_ret).cumprod() * v0
        start_val = pd.Series([v0], index=[selected.index[0]], dtype="float64")
        equity = pd.concat([start_val, growth])
        equity.index = selected.index.copy()
        equity.index.name = selected.index.name or "Date"
        equity.name = "equity_curve"
    else:
        price_relatives = selected.div(selected.iloc[0], axis=1)
        equity = v0 * price_relatives.dot(w)
        equity.index.name = selected.index.name or "Date"
        equity.name = "equity_curve"
        port_ret = simple_returns(equity, drop_first=True)
        port_ret.name = "portfolio_return"

    return PortfolioResult(
        mode=mode,
        weights=w,
        asset_returns=asset_ret,
        portfolio_returns=port_ret,
        equity_curve=equity,
        initial_capital=v0,
        assets=assets,
    )


def asset_return_summary(
    prices: pd.DataFrame,
    trading_days: int = config.TRADING_DAYS,
) -> pd.DataFrame:
    """Compute per-asset total return, CAGR, and annualised volatility.

    Follows ``docs/methodology.md`` Section 4:
      - ``total_return = P_end / P_start - 1``
      - ``cagr = (P_end / P_start)^(trading_days / N) - 1``
      - ``annualised_volatility = std(R_daily, ddof=1) * sqrt(trading_days)``

    Args:
        prices: Cleaned wide-format price DataFrame with no ``NaN`` values and
            at least 2 rows.
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        DataFrame indexed by asset symbol with columns
        ``["total_return", "cagr", "annualised_volatility"]``.
    """
    if not isinstance(prices, pd.DataFrame) or len(prices) < 2:
        raise ValueError("prices must be a DataFrame with at least 2 rows.")
    if prices.isna().any().any():
        raise ValueError("prices contains NaN values; clean prices before summarizing.")

    rets = simple_returns(prices, drop_first=True)
    n_obs = len(rets)

    rows = []
    for col in prices.columns:
        ratio = float(prices[col].iloc[-1] / prices[col].iloc[0])
        total_ret = ratio - 1.0
        cagr = (ratio ** (trading_days / n_obs)) - 1.0
        ann_vol = float(rets[col].std(ddof=1) * math.sqrt(trading_days))
        rows.append(
            {
                "asset": col,
                "total_return": total_ret,
                "cagr": cagr,
                "annualised_volatility": ann_vol,
            }
        )

    return pd.DataFrame(rows).set_index("asset")


def covariance_matrix(
    returns: pd.DataFrame,
    annualise: bool = True,
    trading_days: int = config.TRADING_DAYS,
) -> pd.DataFrame:
    """Compute sample covariance matrix (``ddof=1``) of simple returns.

    Args:
        returns: Aligned daily simple returns DataFrame (no ``NaN`` values).
        annualise: If ``True`` (default), multiply by ``trading_days``.
        trading_days: Trading days per year (defaults to ``config.TRADING_DAYS``).

    Returns:
        Symmetric sample covariance DataFrame.
    """
    if not isinstance(returns, pd.DataFrame) or len(returns) < 2:
        raise ValueError("returns must be a DataFrame with at least 2 rows.")
    if returns.isna().any().any():
        raise ValueError("returns contains NaN values; align/clean returns first.")

    cov = returns.cov(ddof=1)
    if annualise:
        cov = cov * float(trading_days)
    return cov


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix of simple returns.

    Args:
        returns: Aligned daily simple returns DataFrame (no ``NaN`` values).

    Returns:
        Symmetric correlation DataFrame with diagonal entries equal to ``1.0``.
    """
    if not isinstance(returns, pd.DataFrame) or len(returns) < 2:
        raise ValueError("returns must be a DataFrame with at least 2 rows.")
    if returns.isna().any().any():
        raise ValueError("returns contains NaN values; align/clean returns first.")

    return returns.corr()


def portfolio_volatility(
    weights: Mapping[str, float] | pd.Series,
    cov: pd.DataFrame,
) -> float:
    """Compute portfolio volatility from weights and a covariance matrix.

    Formula:
        $$\\sigma_p = \\sqrt{\\mathbf{w}^\\top \\Sigma \\mathbf{w}}$$

    Args:
        weights: Long-only fractional weights matching ``cov`` assets.
        cov: Square covariance matrix DataFrame (daily or annualised).

    Returns:
        Portfolio volatility in the same units/periodicity as ``cov``.

    Raises:
        ValueError: If weights are invalid, ``cov`` is not square/aligned, or
            variance is materially negative.
    """
    if not isinstance(cov, pd.DataFrame) or cov.empty:
        raise ValueError("cov must be a non-empty DataFrame.")
    if list(cov.index) != list(cov.columns):
        raise ValueError("cov index and columns must match in the same order.")

    assets = list(cov.columns)
    weights_map, _ = normalize_weights_input(weights)
    w = validate_weights(weights_map, assets).to_numpy(dtype="float64")
    sigma = cov.to_numpy(dtype="float64")

    var = float(w @ sigma @ w)
    if var < -1e-12:
        raise ValueError(
            f"Covariance matrix yielded negative portfolio variance: {var}."
        )
    return float(math.sqrt(max(var, 0.0)))


def correlation_intelligence(
    corr: pd.DataFrame,
    threshold: float = 0.8,
    weights: Mapping[str, float] | pd.Series | None = None,
    cov: pd.DataFrame | None = None,
) -> CorrelationIntelligence:
    """Analyse pairwise correlations and compute the diversification ratio.

    Formula:
        $$\\text{DR} = \\frac{\\sum_i w_i \\sigma_i}{\\sigma_p}$$

    When ``cov`` is provided, asset volatilities $\\sigma_i = \\sqrt{\\Sigma_{ii}}$
    and $\\sigma_p = \\sqrt{\\mathbf{w}^\\top \\Sigma \\mathbf{w}}$ are used.
    When ``cov`` is omitted, unit volatilities are assumed on ``corr`` (and
    equal weights are used if ``weights`` is omitted). The exact basis is
    recorded in ``diversification_basis``.

    Args:
        corr: Square correlation matrix DataFrame.
        threshold: Absolute correlation threshold for flagging pairs (default 0.8).
        weights: Optional long-only fractional weights.
        cov: Optional covariance matrix (daily or annualised; scale cancels in DR).

    Returns:
        :class:`CorrelationIntelligence` dataclass (plain data, no plotting).
    """
    if not isinstance(corr, pd.DataFrame) or corr.empty:
        raise ValueError("corr must be a non-empty DataFrame.")
    if list(corr.index) != list(corr.columns):
        raise ValueError("corr index and columns must match in the same order.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")

    assets = list(corr.columns)
    n = len(assets)
    corr_vals = corr.to_numpy(dtype="float64")

    pairs: list[tuple[str, str, float]] = []
    upper_vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            c = float(corr_vals[i, j])
            upper_vals.append(c)
            if abs(c) >= threshold:
                pairs.append((str(assets[i]), str(assets[j]), c))

    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    avg_pairwise = float(np.mean(upper_vals)) if upper_vals else float("nan")

    if cov is not None:
        if list(cov.index) != assets or list(cov.columns) != assets:
            raise ValueError("cov index/columns must match corr assets in order.")
        if weights is None:
            w_series = validate_weights({a: 1.0 / n for a in assets}, assets)
            basis = "equal_weight_cov"
        else:
            w_map, _ = normalize_weights_input(weights)
            w_series = validate_weights(w_map, assets)
            basis = "weighted_cov"
        w_vec = w_series.to_numpy(dtype="float64")
        asset_vols = np.sqrt(np.maximum(np.diag(cov.to_numpy(dtype="float64")), 0.0))
        sigma_p = portfolio_volatility(w_series, cov)
        weighted_avg_vol = float(np.dot(w_vec, asset_vols))
    else:
        if weights is None:
            w_series = validate_weights({a: 1.0 / n for a in assets}, assets)
            basis = "equal_weight_corr"
        else:
            w_map, _ = normalize_weights_input(weights)
            w_series = validate_weights(w_map, assets)
            basis = "weighted_corr"
        w_vec = w_series.to_numpy(dtype="float64")
        weighted_avg_vol = float(np.sum(w_vec))  # unit vols
        sigma_p = portfolio_volatility(w_series, corr)

    if sigma_p <= 0.0:
        raise ValueError("Portfolio volatility is zero; diversification ratio is undefined.")
    dr = weighted_avg_vol / sigma_p

    return CorrelationIntelligence(
        high_correlation_pairs=pairs,
        threshold=float(threshold),
        average_pairwise_correlation=avg_pairwise,
        diversification_ratio=float(dr),
        diversification_basis=basis,
    )
