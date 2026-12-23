# QuantEdge Architecture

## Planned Package Layout

```text
QuantEdge/
├── app.py                  # Streamlit entry point (sidebar + routing, no business logic)
├── app_pages/              # Phase 8: Streamlit pages (overview, risk, backtest, comparison, ...)
├── config.py               # Single source of truth for constants and paths
├── requirements.txt        # Python dependencies
├── README.md               # Setup, usage, and disclaimer
├── .env.example            # Placeholder environment variables
├── .gitignore              # Git ignore rules
├── data/
│   ├── sample_prices.csv       # Real adjusted-close wide sample dataset
│   ├── sample_prices_long.csv  # Real adjusted-close + volume long sample dataset
│   └── processed/              # Cached downloads & runtime artifacts
├── core/                   # Phase 1: Data Engine
│   ├── data_loader.py      # CSV (wide/long) + yfinance cached loader
│   ├── validation.py       # ValidationReport & data-quality checks
│   ├── preprocessing.py    # Duplicate & missing-data cleaning (non-mutating)
│   └── returns.py          # Simple, log, cumulative, and aligned returns
├── portfolio/              # Phase 2: Portfolio construction & optimisation
│   ├── portfolio_manager.py
│   ├── allocation.py
│   └── optimization.py
├── risk/                   # Phase 3 (stress_testing in Phase 6)
│   ├── volatility.py
│   ├── sharpe.py
│   ├── drawdown.py
│   ├── var_cvar.py
│   ├── risk_report.py
│   └── stress_testing.py
├── strategies/             # Phase 4: Trading signals & backtesting
│   ├── moving_average.py
│   ├── signals.py
│   ├── backtester.py
│   └── comparison.py
├── simulation/             # Phase 5: Monte Carlo simulation
│   └── monte_carlo.py
├── ml/                     # Phase 6: Anomaly detection
│   └── anomaly_detection.py
├── visualization/          # Phase 7: Plotly charts & dashboard helpers
│   ├── charts.py
│   └── dashboard.py
├── database/               # Phase 7: SQLite persistence
│   └── db.py
├── tests/                  # pytest test suite (engine, charts, database, comparison, app)
└── docs/                   # Locked methodology, architecture, limitations
```

## Phase 1 Data Flow

```text
CSV (wide/long) or yfinance (auto_adjust=True, cached in data/processed/)
        │
        ▼
core.data_loader.MarketData (prices DataFrame, optional volume DataFrame, source metadata)
        │
        ▼
core.validation.validate_prices(prices, ...) ──► ValidationReport (errors, warnings, is_valid)
        │
        ▼
core.preprocessing.clean_prices(prices, ...) ──► (cleaned_prices, CleaningSummary)
        │
        ▼
core.returns (simple_returns, log_returns, cumulative_returns, align_returns)
```

## Design Principles

- **Single source of truth:** All constants live in `config.py`.
- **Separation of concerns:** Business logic resides in pure Python packages; `app.py` only coordinates UI.
- **Immutability:** Preprocessing and return functions never mutate caller DataFrames.
- **Explicit diagnostics:** Data cleaning and validation always report counts and warnings rather than silently altering data.

## Phase 4 Backtester Data Flow & Complexity

```text
Cleaned prices (T+1 x A) + validated weights (A) + MovingAverageCrossover(short, long, execution_lag)
        │
        ▼
strategies.signals.sma(prices, n)               ──► rolling mean O(T·A)
        │
        ▼
strategies.signals.crossover_signal(...)        ──► {0, 1, NaN} state signals O(T·A)
        │
        ▼
strategies.signals.signals_to_positions(...)    ──► shifted positions {0, 1}, NaN->0 O(T·A)
        │
        ▼
strategies.backtester.run_backtest(...)
  ├── Per-asset returns & additive costs        ──► O(T·A)
  ├── Portfolio & benchmark return weighting    ──► O(T·A)
  ├── Equity curves (incl. V0 at t0)            ──► O(T)
  ├── Per-asset trade extraction                ──► O(T·A)
  └── Phase 3 RiskReports (strategy, benchmark) ──► O(T)
```

**Complexity:** Total time complexity is **$O(T \cdot A)$** and total memory complexity is **$O(T \cdot A)$**, where $T$ is the number of price bars and $A$ is the number of assets.

## Phase 5 Monte Carlo Data Flow & Complexity

```text
PortfolioResult.portfolio_returns (N daily simple returns, constant-weight)   [or user overrides E, sigma_a]
        │
        ▼
simulation.monte_carlo.calibrate_log_parameters(...)  ──► l = ln(1+R); mu = mean(l), sigma = std(l, ddof=1)   O(N)
        │
        ▼
numpy.random.default_rng(seed)                        ──► Z ~ N(0,1) of shape (S, H)  (or bootstrap indices)   O(S·H)
        │
        ▼
_paths_from_shocks(Z, V0, mu, sigma)                  ──► V_t = V0·exp(cumsum(mu + sigma·Z)), column 0 = V0   O(S·H)
        │
        ▼
run_monte_carlo(...)
  ├── Percentile bands p5/p25/p50/p75/p95 + mean per day        ──► O(S·H log S)
  ├── Terminal summary (median, mean, p5, p95, P(loss), ES95)   ──► O(S)
  ├── Per-path max drawdown (vectorised running max, incl. V0)  ──► O(S·H)
  └── Parameter-uncertainty range for the annualised log drift  ──► O(1)
```

**Complexity:** For $S$ simulations and $H$ days, time is **$O(S \cdot H)$** for path generation and drawdowns
(plus an $O(S \log S)$ quantile step per day) and memory is **$O(S \cdot H)$** (one float64 array). Hard caps
(`MAX_SIMULATIONS`, `MAX_HORIZON_DAYS`, `MAX_TOTAL_CELLS` = 25M cells, about 200 MB) bound resource use.
At the cap a run takes about 2 seconds. All randomness comes from a local seeded `Generator`; the global NumPy RNG is never touched.

## Phase 6 Stress Testing & Anomaly Detection Data Flow

```text
cleaned prices ──► core.returns.simple_returns ──► asset_returns (N x A)      market factor = prices["SPY"]
        │
        ▼
risk.stress_testing.run_stress_tests(asset_returns, weights, market_returns)
  ├── estimate_betas: beta_i = Cov(R_i, R_m) / Var(R_m), R^2             ──► O(N·A)
  ├── market shocks: sum_i w_i · max(beta_i · m, -1) + contributions     ──► O(A · n_shocks)
  ├── volatility shocks: R' = mean + k(R - mean), VaR/CVaR/MDD           ──► O(N · n_k)
  ├── historical replay: compound returns on (start, end]                ──► O(N · n_scenarios)
  └── empirical worst h-day windows via cumulative log sums              ──► O(N · n_h)

PortfolioResult.portfolio_returns (N daily simple returns)
        │
        ▼
ml.anomaly_detection.build_anomaly_features(window=W)  ──► 5 trailing features, first W rows dropped   O(N·W)
        │
        ▼
StandardScaler.fit(train) ──► IsolationForest(random_state, contamination).fit(train)                   O(T·psi·log psi)
        │
        ▼
scores = -score_samples, flags = predict == -1, flagged table sorted by score
```

**Complexity:** Stress testing is linear in the number of observations for every component (the worst-window
search uses prefix sums, not a nested loop). Anomaly features cost $O(N \cdot W)$ for the rolling windows and
the forest costs $O(T \cdot \psi \log \psi)$ for $T$ trees of sub-sample size $\psi$; 10,000 rows run in about
0.4 seconds. No module touches the global NumPy random state or mutates its inputs.

## Phase 7 Visualization & Persistence Data Flow

```text
engine results (RiskReport, BacktestResult, MonteCarloResult, StressTestResult, AnomalyResult)
        │
        ├──► visualization.charts.*_chart(...)    pure functions ──► plotly Figure (disclaimer inside)   O(points)
        │
        ├──► visualization.dashboard.*_cards / *_display_table   pure formatting ──► MetricCard / DataFrame of strings
        │          └── render_* (lazy Streamlit import) draw cards, figures, tables, warnings, disclaimers
        │
        └──► database.db.Database.save_*(...)
                 payload builder ──► to_jsonable (strict JSON, tagged pandas) ──► size check ──► INSERT (bound params)
                 get_run(...) ◄── from_payload re-hydrates DataFrames / Series
```

Dependencies point one way: `visualization` and `database` import the engine result types, and the engine
never imports either of them. Chart and formatting functions are pure and can be tested without Streamlit;
only the five `render_*` helpers import Streamlit, lazily, so the rest of the package imports without it.
Phase 8 pages combine these pieces and contain no calculations of their own.

## Phase 8 Application Data Flow

```text
app.py                      sidebar: data source, assets, weights, mode, capital, risk-free rate
  │                                      │
  │                       app_pages.common.build_context ──► Context (cleaned prices, validated weights, signature)
  ▼
section radio ──► app_pages/<page>.render(ctx)
     overview        data summary, rebased prices, weights, correlation intelligence
     risk            compute_portfolio ──► build_risk_report ──► cards + charts
     backtest        run_backtest(strategy, cost)                       (Run button)
     comparison      strategies.comparison.compare_strategies(presets)  (Run button)
     monte_carlo     run_monte_carlo(portfolio returns)                 (Run button)
     stress_anomaly  run_stress_tests_from_prices / detect_anomalies    (Run buttons)
     saved           Database list / open / delete                      (no market data needed)
        │
        ├── results kept in st.session_state with an input signature (hidden if inputs change)
        └── "Save this result" ──► ensure_portfolio ──► Database.save_*  (refuses a name with different settings)
```

Dependencies point one way: pages import the engine, `visualization` and `database`; none of those import
the pages. `strategies/comparison.py` sits next to the backtester and is imported by `visualization.dashboard`
only for its result type. Data loading and cleaning are cached with `st.cache_data`; the SQLite connection is
shared with `st.cache_resource`.
