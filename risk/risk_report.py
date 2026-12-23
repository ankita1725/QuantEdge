"""Aggregated risk report builder combining all Phase 3 risk metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import warnings

import pandas as pd

import config
from portfolio.portfolio_manager import PortfolioResult
from risk import _validate_numeric_series
from risk.drawdown import calmar_ratio, equity_from_returns, max_drawdown
from risk.sharpe import annualised_return_cagr, sharpe_ratio, sortino_ratio
from risk.var_cvar import historical_cvar, historical_var
from risk.volatility import annualised_volatility


@dataclass
class RiskReport:
    """Structured risk summary for a portfolio or single return series.

    Attributes:
        mode: Portfolio rebalancing mode (``"constant_weight"``,
            ``"buy_and_hold"``) or a custom label (e.g. ``"SPY"``, ``"custom"``).
        n_observations: Number of daily return observations ``N``.
        total_return: Cumulative simple return ``V_end / V_start - 1``.
        cagr: Annualised return (CAGR).
        annualised_volatility: Annualised volatility (``ddof=1``).
        sharpe: Annualised Sharpe ratio (``NaN`` if excess std is 0).
        sortino: Annualised Sortino ratio (``NaN`` if downside dev is 0).
        max_drawdown: Maximum drawdown (``<= 0``).
        calmar: Calmar ratio ``CAGR / |MDD|`` (``NaN`` if ``MDD == 0``).
        var_95: 1-day historical VaR at ``confidence`` (positive loss fraction).
        cvar_95: 1-day historical CVaR at ``confidence`` (positive loss fraction).
        rf_annual: Annual risk-free rate used for Sharpe/Sortino.
        confidence: Confidence level used for VaR/CVaR.
        warnings: Human-readable warnings collected during report generation.
    """

    mode: str
    n_observations: int
    total_return: float
    cagr: float
    annualised_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_95: float
    cvar_95: float
    rf_annual: float
    confidence: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return all report metrics as a plain dictionary."""
        return {
            "mode": self.mode,
            "n_observations": self.n_observations,
            "total_return": self.total_return,
            "cagr": self.cagr,
            "annualised_volatility": self.annualised_volatility,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "max_drawdown": self.max_drawdown,
            "calmar": self.calmar,
            "var_95": self.var_95,
            "cvar_95": self.cvar_95,
            "rf_annual": self.rf_annual,
            "confidence": self.confidence,
            "warnings": list(self.warnings),
        }

    def to_frame(self) -> pd.DataFrame:
        """Return a display-ready single-column DataFrame of metrics."""
        conf_pct = f"{self.confidence * 100:.0f}%"
        rows = [
            ("Mode", self.mode),
            ("Observations (N)", self.n_observations),
            ("Total Return", f"{self.total_return:+.4%}"),
            ("CAGR", f"{self.cagr:+.4%}"),
            ("Annualised Volatility", f"{self.annualised_volatility:.4%}"),
            ("Sharpe Ratio", "NaN" if math.isnan(self.sharpe) else f"{self.sharpe:.4f}"),
            ("Sortino Ratio", "NaN" if math.isnan(self.sortino) else f"{self.sortino:.4f}"),
            ("Max Drawdown", f"{self.max_drawdown:.4%}"),
            ("Calmar Ratio", "NaN" if math.isnan(self.calmar) else f"{self.calmar:.4f}"),
            (f"VaR ({conf_pct}, 1d)", f"{self.var_95:.4%}"),
            (f"CVaR ({conf_pct}, 1d)", f"{self.cvar_95:.4%}"),
            ("Risk-Free Rate (annual)", f"{self.rf_annual:.2%}"),
        ]
        return pd.DataFrame(rows, columns=["Metric", "Value"]).set_index("Metric")


def _assemble_report(
    returns: pd.Series,
    equity: pd.Series,
    mode: str,
    rf_annual: float,
    confidence: float,
) -> RiskReport:
    """Compute all metrics and collect diagnostics into a RiskReport."""
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    eq = _validate_numeric_series(
        equity, name="equity", min_length=2, strictly_positive=True
    )

    n_obs = len(s)
    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = annualised_return_cagr(eq)
    ann_vol = annualised_volatility(s)
    sharpe = sharpe_ratio(s, rf_annual=rf_annual)
    sortino = sortino_ratio(s, rf_annual=rf_annual)
    mdd = max_drawdown(eq)
    calmar = calmar_ratio(eq)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        var_val = historical_var(s, confidence=confidence)
        cvar_val = historical_cvar(s, confidence=confidence)

    collected_warnings: list[str] = []
    if n_obs < config.MIN_OBSERVATIONS_RISK:
        collected_warnings.append(
            f"Short sample: {n_obs} daily return observation(s) "
            f"(recommended minimum is {config.MIN_OBSERVATIONS_RISK}); "
            "VaR/CVaR and annualised metrics may be unreliable."
        )
    if math.isnan(sharpe):
        collected_warnings.append(
            "Sharpe ratio is NaN because excess return standard deviation is "
            f"<= ZERO_VOLATILITY_TOLERANCE ({config.ZERO_VOLATILITY_TOLERANCE:.0e})."
        )
    if math.isnan(sortino):
        collected_warnings.append(
            "Sortino ratio is NaN because downside deviation is "
            f"<= ZERO_VOLATILITY_TOLERANCE ({config.ZERO_VOLATILITY_TOLERANCE:.0e})."
        )
    if math.isnan(calmar):
        collected_warnings.append(
            "Calmar ratio is NaN because max drawdown is 0."
        )

    return RiskReport(
        mode=mode,
        n_observations=n_obs,
        total_return=total_ret,
        cagr=cagr,
        annualised_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=mdd,
        calmar=calmar,
        var_95=var_val,
        cvar_95=cvar_val,
        rf_annual=float(rf_annual),
        confidence=float(confidence),
        warnings=collected_warnings,
    )


def build_risk_report(
    portfolio_result: PortfolioResult,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
    confidence: float = config.VAR_CONFIDENCE,
) -> RiskReport:
    """Build a :class:`RiskReport` from a Phase 2 :class:`PortfolioResult`.

    Preserves ``portfolio_result.mode`` (``"constant_weight"`` or
    ``"buy_and_hold"``) and uses its exact equity curve (including ``V0``).

    Args:
        portfolio_result: Result from ``portfolio.portfolio_manager.compute_portfolio``.
        rf_annual: Annual risk-free rate (defaults to ``config.RISK_FREE_RATE_ANNUAL``).
        confidence: Confidence level for historical VaR/CVaR (default 0.95).

    Returns:
        Structured :class:`RiskReport`.
    """
    if not isinstance(portfolio_result, PortfolioResult):
        raise ValueError(
            "portfolio_result must be a PortfolioResult instance, "
            f"got {type(portfolio_result).__name__}."
        )
    return _assemble_report(
        returns=portfolio_result.portfolio_returns,
        equity=portfolio_result.equity_curve,
        mode=portfolio_result.mode,
        rf_annual=rf_annual,
        confidence=confidence,
    )


def build_risk_report_from_returns(
    returns: pd.Series,
    rf_annual: float = config.RISK_FREE_RATE_ANNUAL,
    confidence: float = config.VAR_CONFIDENCE,
    label: str = "custom",
) -> RiskReport:
    """Build a :class:`RiskReport` directly from a simple daily return Series.

    Args:
        returns: Daily simple returns Series (at least 2 finite observations).
        rf_annual: Annual risk-free rate (defaults to ``config.RISK_FREE_RATE_ANNUAL``).
        confidence: Confidence level for historical VaR/CVaR (default 0.95).
        label: Mode / series label shown in the report (default ``"custom"``).

    Returns:
        Structured :class:`RiskReport`.
    """
    s = _validate_numeric_series(returns, name="returns", min_length=2)
    equity = equity_from_returns(s, v0=1.0)
    return _assemble_report(
        returns=s,
        equity=equity,
        mode=label,
        rf_annual=rf_annual,
        confidence=confidence,
    )
