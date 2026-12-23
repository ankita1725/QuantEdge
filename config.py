"""Central configuration for QuantEdge.

Single source of truth for all constants, default tickers, date ranges,
thresholds, and filesystem paths. No credentials belong in this file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Financial & Statistical Conventions
# ---------------------------------------------------------------------------
TRADING_DAYS: int = 252
DEFAULT_TICKERS: list[str] = ["AAPL", "MSFT", "GOOGL", "NVDA", "SPY"]
DEFAULT_START: str = "2020-01-01"
# NOTE: DEFAULT_END is exclusive in yfinance.download(..., end=DEFAULT_END),
# so the bundled sample dataset ends on 2025-12-30.
DEFAULT_END: str = "2025-12-31"
RISK_FREE_RATE_ANNUAL: float = 0.0  # User-adjustable in later phases

# ---------------------------------------------------------------------------
# Data Validation & Preprocessing Thresholds
# ---------------------------------------------------------------------------
MIN_OBSERVATIONS_LOAD: int = 60
MIN_OBSERVATIONS_RISK: int = 252
MAX_FFILL_DAYS: int = 3
WEIGHT_SUM_TOLERANCE: float = 1e-8
ZERO_VOLATILITY_TOLERANCE: float = 1e-12
SUSPICIOUS_RETURN_THRESHOLD: float = 0.40  # |daily return| > 40% flagged

# ---------------------------------------------------------------------------
# Backtesting & Risk Defaults
# ---------------------------------------------------------------------------
TRANSACTION_COST_BPS: float = 5.0
VAR_CONFIDENCE: float = 0.95

# ---------------------------------------------------------------------------
# Monte Carlo Safety Caps
# ---------------------------------------------------------------------------
MAX_SIMULATIONS: int = 50_000
MAX_HORIZON_DAYS: int = 2_520
MAX_TOTAL_CELLS: int = 25_000_000

# ---------------------------------------------------------------------------
# Stress Testing Defaults (Phase 6)
# ---------------------------------------------------------------------------
STRESS_MARKET_TICKER: str = "SPY"
STRESS_MARKET_SHOCKS: tuple[float, ...] = (-0.10, -0.20, -0.30, -0.40)
STRESS_VOL_MULTIPLIERS: tuple[float, ...] = (1.5, 2.0, 3.0)
STRESS_EMPIRICAL_HORIZONS: tuple[int, ...] = (1, 5, 21)
# Hindsight windows: S&P 500 closing peak -> closing trough (inclusive end date).
STRESS_HISTORICAL_SCENARIOS: dict[str, tuple[str, str]] = {
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
    "Jul-Aug 2024 selloff": ("2024-07-16", "2024-08-05"),
    "2025 tariff selloff": ("2025-02-19", "2025-04-08"),
}

# ---------------------------------------------------------------------------
# Anomaly Detection Defaults (Phase 6)
# ---------------------------------------------------------------------------
ANOMALY_WINDOW: int = 21
ANOMALY_CONTAMINATION: float = 0.02
ANOMALY_N_ESTIMATORS: int = 200
ANOMALY_RANDOM_STATE: int = 42
ANOMALY_Z_CLIP: float = 10.0
MIN_OBSERVATIONS_ANOMALY: int = 100  # feature rows required after the burn-in

# ---------------------------------------------------------------------------
# Visualization & Persistence (Phase 7)
# ---------------------------------------------------------------------------
# Categorical series colours (fixed order, never cycled).
CHART_COLORS: tuple[str, ...] = (
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
CHART_NEUTRAL: str = "#878787"
CHART_HEIGHT: int = 420
MC_FAN_SAMPLE_PATHS: int = 30
DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent / "data" / "processed" / "quantedge.db"
DB_SCHEMA_VERSION: int = 1
MAX_STORED_RESULT_BYTES: int = 5_000_000

# ---------------------------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_PRICES_PATH: Path = DATA_DIR / "sample_prices.csv"
SAMPLE_PRICES_LONG_PATH: Path = DATA_DIR / "sample_prices_long.csv"

# --- Phase 8: strategy comparison ---------------------------------------------------------
# Fixed, conventional moving-average pairs declared in advance. They are NOT tuned on the
# sample data; the comparison never searches over windows (docs/methodology.md Section 16).
COMPARISON_PRESETS: dict[str, tuple[int, int, int]] = {
    "SMA 20/50, lag 1": (20, 50, 1),
    "SMA 20/50, lag 2": (20, 50, 2),
    "SMA 50/200, lag 1": (50, 200, 1),
    "SMA 50/200, lag 2": (50, 200, 2),
}
BENCHMARK_LABEL: str = "Buy and hold"
MAX_COMPARED_STRATEGIES: int = 7  # plus the benchmark = 8 = len(CHART_COLORS)
