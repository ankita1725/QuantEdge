# QuantEdge — AI-Powered Portfolio Risk & Strategy Lab

QuantEdge is a Python quantitative finance research platform built with
Streamlit, pandas, NumPy, SciPy, scikit-learn, Plotly, yfinance, sqlite3,
and pytest.

> **Current status:** All 8 phases complete - data engine, portfolio engine,
> risk analytics, moving-average backtester (with look-ahead tests), strategy
> comparison, Monte Carlo simulation, stress testing, Isolation Forest anomaly
> detection, Plotly charts, SQLite persistence and the Streamlit app.

## Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (cmd.exe):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Optional environment file

Copy `.env.example` to `.env` if you want to override placeholder settings.
No API keys are required for offline CSV usage or `yfinance`.

## Running Tests

```bash
pytest -v
```

## Running the App

```bash
streamlit run app.py
```

The sidebar sets the data (bundled offline sample, your own CSV, or a Yahoo Finance download), the
assets and weights (which must total exactly 100% - they are never rescaled for you), the portfolio mode,
starting capital and risk-free rate. The sections are:

| Section | What it does |
|---|---|
| Overview | Data summary, rebased prices, weights, correlation and diversification |
| Portfolio and risk | Return, volatility, Sharpe, Sortino, drawdown, VaR and CVaR with charts |
| Backtest | Long/flat moving-average strategy against buy and hold, with costs and execution lag |
| Strategy comparison | Fixed moving-average settings side by side (nothing optimised or ranked) |
| Monte Carlo | Model-based scenarios for the portfolio's future value |
| Stress and anomalies | Market, volatility and historical what-if scenarios; unusual-day detection |
| Saved results | Browse and delete results saved to the local SQLite database |

Saved results go to `data/processed/quantedge.db` (change it with the `QUANTEDGE_DB_PATH` environment
variable). The file is local, unencrypted and git-ignored. On a public `*.streamlit.app` deployment the
app instead keeps each visitor's saved results in a private in-memory database (see limitation 30).

## Documentation

- [Methodology & Locked Conventions](docs/methodology.md)
- [Architecture](docs/architecture.md)
- [Known Limitations](docs/limitations.md)

## Disclaimer

QuantEdge is an **educational and research tool only**. It does **not**
constitute financial, investment, tax, or legal advice. Historical market
data, simulations, and backtests do **not** guarantee future performance.
