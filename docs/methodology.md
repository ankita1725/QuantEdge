# QuantEdge Financial & Statistical Methodology

This document defines the **locked financial conventions** for QuantEdge.
Every module in Phases 1–8 **must** adhere strictly to these definitions.
Any proposed deviation must be flagged and approved before implementation.

Constants referenced below are defined once in `config.py`.

---

## 1. Prices

- Use **split- and dividend-adjusted close** prices (`yfinance` with `auto_adjust=True`).
- The price table index must be a **timezone-naive, strictly sorted (ascending), unique `DatetimeIndex`**.
- Duplicate dates are resolved according to Section 11 (keep last, reported).

## 2. Returns

- **Simple returns** are used for **all** portfolio aggregation, risk metrics, and backtests:
  $$R_t = \frac{P_t}{P_{t-1}} - 1$$
- **Log returns** are provided **only** for single-asset statistics and Monte Carlo calibration:
  $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(1 + R_t)$$
- **Log returns are never summed across assets** to compute portfolio returns (logarithm is nonlinear; cross-asset aggregation uses simple returns).

## 3. Portfolio Return

- **Default mode:** constant-weight (**daily rebalanced**):
  $$R_{p,t} = \mathbf{w} \cdot \mathbf{R}_t = \sum_i w_i R_{i,t}$$
- **Alternative mode:** **buy-and-hold** (drifting weights over time).
- The rebalancing mode used must **always** be displayed explicitly in outputs.
- **Constraints (v1, long-only):** all weights $w_i \ge 0$ and $\left|\sum_i w_i - 1\right| \le 10^{-8}$ (`WEIGHT_SUM_TOLERANCE`).
- **No silent renormalisation:** invalid weights always raise a `ValueError`.
- **No daily transaction costs in the portfolio engine** (transaction costs are applied only in the backtester).

## 3b. Buy-and-Hold Portfolio Math & Equity Curve

- Under **buy-and-hold** (drifting weights), shares are fixed at $t_0$ using initial capital $V_0$ and initial weights $w_i$:
  $$V_t = V_0 \sum_i w_i \frac{P_{i,t}}{P_{i,0}}$$
- Daily simple portfolio return is derived from consecutive portfolio values:
  $$R_{p,t} = \frac{V_t}{V_{t-1}} - 1$$
- Realised weights drift over time according to relative asset performance:
  $$w_{i,t} = \frac{w_i (P_{i,t} / P_{i,0})}{V_t / V_0}$$
- **Equity curve definition (both modes):** the equity curve always **includes the starting value** $V_0$ at the first price date $t_0$. Under `constant_weight`:
  $$V_t = V_0 \prod_{s=1}^{t} (1 + R_{p,s})$$

## 4. Annualisation & Sharpe Ratio

With `TRADING_DAYS = 252`:

- **Annualised Volatility:**
  $$\sigma_{\text{ann}} = \text{std}(R_{\text{daily}}, \text{ddof}=1) \times \sqrt{252}$$
- **Annualised Return (CAGR):**
  $$\text{CAGR} = \left(\frac{V_{\text{end}}}{V_{\text{start}}}\right)^{252 / N} - 1$$
  where $N$ is the number of daily return observations.
- **Daily Risk-Free Rate:**
  $$r_{f,\text{daily}} = (1 + r_{f,\text{annual}})^{1 / 252} - 1$$
  Default `RISK_FREE_RATE_ANNUAL = 0.0` (user-adjustable in later phases).
- **Sharpe Ratio:**
  $$\text{Sharpe} = \frac{\text{mean}(R_{\text{daily}} - r_{f,\text{daily}}) \times 252}{\text{std}(R_{\text{daily}} - r_{f,\text{daily}}, \text{ddof}=1) \times \sqrt{252}}$$
- The same convention is used across all modules.

## 5. Sortino Ratio

- Minimum Acceptable Return (MAR) is `r_{f,daily}`.
- **Downside deviation** is computed over **all** $N$ observations (not only the negative ones):
  $$\text{DD}_{\text{daily}} = \sqrt{\frac{1}{N} \sum_{t=1}^{N} \min(R_t - \text{MAR}, 0)^2}$$
- Annualised by multiplying by $\sqrt{252}$:
  $$\text{DD}_{\text{ann}} = \text{DD}_{\text{daily}} \times \sqrt{252}$$

## 6. Maximum Drawdown

- Computed on the **equity curve including the starting value** $V_0$:
  $$\text{DD}_t = \frac{V_t}{\max_{0 \le s \le t} V_s} - 1$$
  $$\text{MDD} = \min_t \text{DD}_t$$
- Reported as a **non-positive** number (negative during drawdowns, `0.0` if the equity curve never declines).

## 7. Value at Risk (VaR) & Conditional VaR (CVaR)

- **1-day historical** VaR and CVaR at confidence level $\alpha$ (default `VAR_CONFIDENCE = 0.95`), reported as **positive loss fractions** (unclipped: a negative VaR indicates a gain at that quantile).
- **Quantile method:** linear interpolation via `np.quantile(R, 1 - alpha, method="linear")`.
- Let $q = \text{quantile}(R, 1 - \alpha, \text{method}=\text{"linear"})$:
  $$\text{VaR}_\alpha = -q$$
  $$\text{CVaR}_\alpha = -\text{mean}\left(R[R \le q]\right)$$
- Emit a warning whenever $N < \text{MIN\_OBSERVATIONS\_RISK}$ (252).

## 8. Backtesting

- **Prices & returns:** cleaned price DataFrame (strictly positive, no `NaN`s). Daily simple returns $R_t = P_t / P_{t-1} - 1$ for $t = 1, \dots, T$.
- **Moving averages:** $\text{SMA}_{n,t} = \text{mean}(P_{t-n+1 \dots t})$ via trailing `rolling(n, min_periods=n)`; `NaN` until `n` prices exist.
- **Signal (state-based, long/flat):** `signal_t = 1` if `SMA_short,t > SMA_long,t` (strictly greater), `0` otherwise (including ties), and `NaN` while either SMA is undefined. Requires integers `1 <= short < long` (defaults `20` and `50`).
- **Execution lag & position:** `pos_t = signal_{t - execution_lag}`, with `NaN` treated as `0` (flat) and `pos_0 = 0` before the first return day. `execution_lag` must be an integer in `{1, 2}` (default `1`):
  - **Lag 1 (optimistic standard):** position held over day `t`'s return is the signal observed at close `t - 1` (execution assumed at the signal day's close).
  - **Lag 2 (conservative):** execution occurs at the close **following** the signal day.
- **Per-asset strategy return (additive one-way cost):**
  $$R_{\text{strat},i,t} = \text{pos}_{i,t} \cdot R_{i,t} - c \cdot |\text{pos}_{i,t} - \text{pos}_{i,t-1}|$$
  where $c = \text{cost\_bps} / 10000$ (default `TRANSACTION_COST_BPS = 5`). Cost is subtracted additively on every position-change day (including the exit day, where `pos = 0` and the return term is `0`). Cash earns `0`.
- **AMENDMENT (locked, multi-asset portfolios):** the strategy runs **per asset**, each with its own long/flat signal (`pos_{i,t} = signal_{i,t - execution_lag}`). The portfolio strategy return is:
  $$R_{\text{strat},p,t} = \sum_i w_i R_{\text{strat},i,t}$$
  with target weights restored daily (frictionless rebalancing between assets is a documented limitation). The transaction cost drag on day `t` is:
  $$c \sum_i w_i \left|\text{pos}_{i,t} - \text{pos}_{i,t-1}\right|$$
- **Buy & Hold benchmark:** evaluated over the identical date range, target weights, and starting capital `V0`, with `pos = 1` on every return day (entry cost `c` charged **once** on the first return day; no exit cost):
  $$R_{\text{bh},p,t} = \sum_i w_i \left(R_{i,t} - c \cdot \mathbb{I}[t = \text{first return day}]\right)$$
- **Equity curves:** both strategy and benchmark equity curves include `V0` at the **first price date** `t_0`: $V_t = V_0 \prod_{s=1}^{t} (1 + R_{p,s})$.
- **Trade extraction (per asset):**
  - A trade opens on return day `t` where `pos_t = 1` after `pos_{t-1} = 0`: `entry_date` is the date of the previous bar (`dates[t - 1]`, whose close is `entry_price = P_{t-1}`), and `first_held_date` is `dates[t]` (first return day held).
  - A closed trade ends on return day `t` where `pos_t = 0` after `pos_{t-1} = 1`: `exit_date` is the date of the previous bar (`dates[t - 1]`, whose close is `exit_price = P_{t-1}`), and `exit_cost_date` is `dates[t]` (the day the exit cost is charged).
  - `gross_return = exit_price / entry_price - 1`.
  - `net_return = prod(1 + R_strat,i,t) - 1` across `[first_held_date .. exit_cost_date]`.
  - An open position at the end of the dataset is marked to market at the last close, flagged `open=True`, with `exit_date=None`, `exit_cost_date=None`, and no exit cost (excluded from closed-trade `n_trades`, `win_rate`, and `profit_factor`).
  - `win_rate` = closed trades with `net_return > 0` divided by closed `n_trades` (`NaN` if `n_trades == 0`).
  - `profit_factor` = `sum(positive net_returns) / |sum(negative net_returns)|` over closed trades (`NaN` if there are no losing closed trades; `0.0` if there are losing trades and no winning trades).

## 9. Monte Carlo Simulation

- **Portfolio-level GBM (daily steps, `dt = 1` trading day):**
  $$x_t = \mu_{\log,\text{daily}} + \sigma_d Z_t, \quad Z_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1), \quad V_t = V_0 \exp\!\left(\sum_{s=1}^{t} x_s\right)$$
  Equivalence to continuous-time GBM $S_{t+dt} = S_t \exp\left[(\mu_{\text{gbm}} - \tfrac{1}{2}\sigma_a^2)dt + \sigma_a\sqrt{dt}Z\right]$:
  $$\mu_{\log,\text{daily}} = \frac{\mu_{\text{gbm}} - \tfrac{1}{2}\sigma_a^2}{252}, \quad \sigma_d = \frac{\sigma_a}{\sqrt{252}}$$
  where $\mu_{\text{gbm}}$ is the continuous expected growth rate of $\mathbb{E}[V_t]$.
- **Historical calibration (default):** from daily simple returns $R$ of a constant-weight portfolio, compute $l_t = \ln(1 + R_t)$; set $\mu_{\log,\text{daily}} = \text{mean}(l)$ and $\sigma_d = \text{std}(l, \text{ddof}=1)$. Requires $R_t > -1$ and $N \ge 2$ (warn when $N < \text{MIN\_OBSERVATIONS\_RISK}$).
- **User overrides:**
  - Supplying simple expected annual return $E$ ($\mathbb{E}[V_{252}/V_0] = 1 + E$) converts via $\mu_{\log,\text{daily}} = \ln(1 + E)/252 - \tfrac{1}{2}\sigma_d^2$.
  - Supplying `annual_volatility` $\sigma_a$ sets $\sigma_d = \sigma_a / \sqrt{252}$.
  - Either override may be supplied independently.
  - **Implied expected annual return:** $\exp(252(\mu_{\log,\text{daily}} + \tfrac{1}{2}\sigma_d^2)) - 1$.
- **Bootstrap mode (`mode="bootstrap"`):** i.i.d. resampling **with replacement** of historical daily log returns $l_t$ (seeded), as a non-normal / fat-tail comparison. User parameter overrides cannot be combined with bootstrap.
- **RNG & reproducibility:** always use a seeded `numpy.random.Generator` (never the global NumPy RNG).
- **Resource caps:** `MAX_SIMULATIONS = 50_000`, `MAX_HORIZON_DAYS = 2520`, `MAX_TOTAL_CELLS = 25_000_000`.
- **Complexity:** $O(S \cdot H)$ time and memory using vectorised cumulative sums (no Python loops over paths).
- **Parameter-uncertainty note:** Historical drift is estimated with a standard error of roughly $\sigma_a / \sqrt{\text{years}}$. On 6 years of data and 29% vol, the annual drift has SE of about 12 percentage points, so the simulated terminal-wealth distribution (which treats $\mu$ as known) is far narrower than the true uncertainty.
- **Mandatory disclaimer:** all outputs must state **"Model-based scenarios, not predictions."**

## 10. Anomaly Detection

- Algorithm: `IsolationForest` applied to `StandardScaler`-scaled features. Defaults live in `config.py`: window `ANOMALY_WINDOW = 21`, `ANOMALY_CONTAMINATION = 0.02`, `ANOMALY_N_ESTIMATORS = 200`, `ANOMALY_RANDOM_STATE = 42`.
- Input is the portfolio's daily **simple** returns $R_t$. With trailing window $W$, the features at date $t$ use only returns dated $\le t$ (never centred or forward-looking windows):
  - `return`: $R_t$.
  - `zscore`: $\dfrac{R_t - \bar R_{t-W..t-1}}{s_{t-W..t-1}}$ using the **prior** window (excludes $t$), sample std (`ddof=1`), denominator floored at `ZERO_VOLATILITY_TOLERANCE`, result clipped to $\pm$ `ANOMALY_Z_CLIP` (10).
  - `rolling_vol`: sample std (`ddof=1`) of $R_{t-W+1..t}$ (daily, not annualised).
  - `rolling_return`: $\prod_{s=t-W+1}^{t}(1+R_s) - 1$.
  - `drawdown`: $L_t / \max(L_{t-W..t}) - 1$, where $L$ is the cumulative growth of the returns and the window includes the level immediately before the first return of the window.
- The first $W$ observations have incomplete windows and are **dropped** (reported as `n_dropped`). At least `MIN_OBSERVATIONS_ANOMALY = 100` feature rows are required for the fit.
- Score: `anomaly_score = -score_samples` (higher = more unusual). A date is flagged when `predict == -1`.
- `contamination` fixes the share of fitted rows that is flagged **by construction**. The number of flags is therefore a parameter choice, not a finding (pure Gaussian noise is flagged at the same rate).
- **Fitting scope:** by default the scaler and forest are fitted on every scored date, so scores are *in-sample* and the score at $t$ depends on later data. An optional `fit_end` fits only on dates $\le$ `fit_end`; scores for dates up to `fit_end` are then provably independent of the future (tested), and later dates are scored out-of-sample.
- Features with zero variance in the fitting window raise an error instead of producing meaningless scores.
- Fixed integer `random_state`; the global NumPy RNG is never touched.
- Interpretation is strictly **descriptive** (flags unusual observations), never predictive.
- Mandatory disclaimer: **"Descriptive flags of statistically unusual observations, not predictions."**

## 11. Missing Data & Duplicate Dates

- **Duplicate dates:** keep the **last** occurrence and explicitly report the count removed.
- **Missing prices (all-or-nothing run-length policy):** a contiguous run of `NaN` values in an asset is forward-filled **only** if the **entire** run has length `<= MAX_FFILL_DAYS` (3), has a prior valid price, **and does not extend to the end of the series**. Runs longer than `MAX_FFILL_DAYS`, leading `NaN` runs (no prior valid price), and trailing `NaN` runs (extending to the end of the series) are left **completely `NaN`** so their rows are dropped after aligning the selected assets. This avoids injecting stale flat prices and fake 0% returns.
- **Never fill missing returns with 0.**
- **Multi-day return caveat:** returns computed immediately following a dropped row span more than one trading day.
- Always report:
  1. Number of cells forward-filled (and count of gaps filled vs. left unfilled).
  2. Number of rows dropped (with dropped row dates, capped at 50).
  3. Number of duplicate dates removed (if any).
- Preprocessing functions must **never mutate** their inputs.

## 12. Diversification Ratio & Correlation Intelligence

- **Diversification Ratio (DR):**
  $$\text{DR} = \frac{\sum_i w_i \sigma_i}{\sigma_p} = \frac{\mathbf{w}^\top \boldsymbol{\sigma}}{\sqrt{\mathbf{w}^\top \Sigma \mathbf{w}}}$$
  where $\sigma_i = \sqrt{\Sigma_{ii}}$ are individual asset volatilities and $\sigma_p$ is portfolio volatility. Note that $\text{DR} \ge 1$ for long-only portfolios with finite non-zero volatility; $\text{DR} = 1$ when assets are perfectly positively correlated. Scaling $\Sigma$ (daily vs. annualised) cancels identically in the numerator and denominator.
- **Correlation Intelligence:**
  - High-correlation pairs are unique unordered asset pairs $(i, j)$ with $i < j$ and $|\rho_{ij}| \ge \text{threshold}$ (default `0.8`).
  - Average pairwise correlation is the arithmetic mean of all strict upper-triangle entries $\rho_{ij}$ ($i < j$).

## 13. Risk Report Definitions & NaN Policy

- A `RiskReport` always records the portfolio rebalancing mode (`constant_weight`, `buy_and_hold`, or a custom label), observation count `N`, total return, CAGR, annualised volatility, Sharpe, Sortino, max drawdown, Calmar ratio, 1-day historical VaR/CVaR, risk-free rate, confidence level, and collected warnings.
- **Calmar Ratio:**
  $$\text{Calmar} = \frac{\text{CAGR}}{|\text{MDD}|}$$
- **Zero-denominator NaN policy (never return `inf`):**
  - `Sharpe = NaN` when excess-return sample standard deviation (`ddof=1`) is `<= ZERO_VOLATILITY_TOLERANCE` (`1e-12`).
  - `Sortino = NaN` when daily downside deviation is `<= ZERO_VOLATILITY_TOLERANCE` (`1e-12`).
  - `Calmar = NaN` when `MDD == 0`.
  - Every `NaN` ratio and any short-sample condition (`N < MIN_OBSERVATIONS_RISK`) is recorded in `RiskReport.warnings`.
- **Unclipped VaR:** 1-day historical VaR is not clipped at zero; a negative VaR means no loss occurred at the `(1 - confidence)` quantile.

## 14. Stress Testing

All stress tests apply to the portfolio's weights as a snapshot (target weights for constant-weight, initial weights for buy-and-hold) and use simple daily returns.

- **Market-shock (single-factor) model.** For each asset the beta against the market series (default `STRESS_MARKET_TICKER = "SPY"`, which may carry zero weight) is the OLS slope on the full sample:
  $$\beta_i = \frac{\operatorname{Cov}(R_i, R_m)}{\operatorname{Var}(R_m)} \quad (\text{ddof}=1)$$
  A market return $m$ maps to asset return $\max(\beta_i m, -1)$ and portfolio return $\sum_i w_i \max(\beta_i m, -1)$. Without flooring this is exactly $\beta_p m$ with $\beta_p = \sum_i w_i \beta_i$, which equals the regression slope of the portfolio's own return series (tested). Contributions $w_i \max(\beta_i m, -1)$ sum to the portfolio return. There is no alpha, no idiosyncratic term and no convexity. Value change $= V_0 \cdot r_p$. Shocks must lie strictly in $(-1, 1)$. Each asset's $R^2$ is reported; $R^2 < 0.30$ on a held asset raises a caveat. Fewer than `MIN_OBSERVATIONS_LOAD` overlapping rows is an error and fewer than `MIN_OBSERVATIONS_RISK` a warning. Defaults: `STRESS_MARKET_SHOCKS = (-10%, -20%, -30%, -40%)`.
- **Volatility shock.** For a multiplier $k > 0$ the stressed portfolio returns are
  $$R'_t = \bar R + k\,(R_t - \bar R), \qquad R'_t \ge -1$$
  so the mean is preserved and the standard deviation scales by exactly $k$. Historical VaR and CVaR on the stressed series follow the Section 7 estimators; because the transform is affine and increasing, $\text{VaR}' = -(\bar R + k(q - \bar R))$ and $\text{CVaR}' = -(\bar R + k(\bar R_{\text{tail}} - \bar R))$ (tested in closed form). A day that would fall below $-100\%$ is floored at $-100\%$ and reported (`floor_binding`). The baseline $k = 1$ row is always included. Max drawdown is computed on the stressed equity with base level 1; a total loss gives $-100\%$. Defaults: `STRESS_VOL_MULTIPLIERS = (1.5, 2.0, 3.0)`.
- **Historical scenario replay.** For a scenario $(\text{start}, \text{end}]$ the realised asset returns on dates strictly after `start` up to and including `end` are applied to the current weights. Reported: constant-weight (daily rebalanced) compounded return $\prod_t(1 + \mathbf{w}^\top \mathbf{R}_t) - 1$, buy-and-hold return $\sum_i w_i(\prod_t (1 + R_{i,t}) - 1)$, max drawdown inside the window, per-asset compounded returns, and value change. Default windows (`STRESS_HISTORICAL_SCENARIOS`) are S&P 500 closing peak-to-trough dates: COVID crash 2020-02-19 to 2020-03-23, 2022 bear market 2022-01-03 to 2022-10-12, Jul-Aug 2024 selloff 2024-07-16 to 2024-08-05, 2025 tariff selloff 2025-02-19 to 2025-04-08. They are hindsight windows. A window not fully covered by the data (or with fewer than 2 trading days) is skipped with a warning, never extrapolated.
- **Empirical worst windows.** For each horizon $h \in$ `STRESS_EMPIRICAL_HORIZONS` (1, 5, 21 days) the worst compounded $h$-day portfolio return in the sample and its end date (descriptive, in-sample).
- Mandatory disclaimer: **"Hypothetical stress scenarios, not predictions."**

## 15. Visualization & Persistence

**Charts (`visualization/charts.py`).** Every builder is a pure function: data in, `plotly.graph_objects.Figure` out. Builders never mutate their inputs, never call `show()` and never write files, so the same figure can be drawn by Streamlit, exported to PNG or serialised with `to_json()`. The plotted arrays are the engine's own arrays, not recomputed approximations (tests compare trace data to the inputs). The only calculations inside a chart are the ones that define it: drawdown $= V_t / \max_{s \le t} V_s - 1$ and rolling annualised volatility $= \operatorname{std}_{\text{ddof}=1}(R_{t-w+1..t})\sqrt{252}$.

- *Colours and series.* Categorical colours come from `config.CHART_COLORS` in a fixed order, so a given series keeps its colour across charts. More than 8 series is an error rather than a recycled palette. Axes carry titles and units, VaR/CVaR are drawn as negative returns on the return axis and their values appear in the legend.
- *Disclaimers live inside the figure.* Monte Carlo charts carry "Model-based scenarios, not predictions.", stress charts "Hypothetical stress scenarios, not predictions.", the anomaly chart "Descriptive flags of statistically unusual observations, not predictions." plus whether the model was fitted in-sample or up to `fit_end`, and the backtest chart says that past performance does not guarantee future results. A figure that is copied into a slide or screenshot therefore keeps its caveat.
- *Monte Carlo fan.* The shaded 5-95% and 25-75% bands and the median come from the stored percentile bands. Individual sample paths are an evenly spaced subset of rows (`MC_FAN_SAMPLE_PATHS`), never a random draw, so the same result always produces the same figure.
- *Empty states.* A stress result in which no historical window is covered by the data produces an explicit "no scenario window covered" figure instead of an empty plot.

**Persistence (`database/db.py`).** Standard-library `sqlite3` only.

- *Schema.* Two tables: `portfolios` (unique name, mode, initial capital, weights as JSON) and `analysis_runs` (kind in `risk | backtest | monte_carlo | stress | anomaly`, parameters, results, disclaimer, UTC timestamp). `PRAGMA foreign_keys = ON` with `ON DELETE CASCADE`: deleting a portfolio deletes its runs. `PRAGMA user_version` stores the schema version; a database written by a newer version is refused instead of being silently misread.
- *Safety.* All values are bound parameters; no SQL is built from user text (tested with an injection string). Portfolio weights are validated with the same `validate_weights` as the engine (long-only, sum 1 within 1e-8, never renormalised). A connection is guarded by a lock, each write is one transaction that rolls back on any failure, and a payload above `MAX_STORED_RESULT_BYTES` (5 MB) is rejected.
- *Strict JSON.* Results are stored as strict JSON: `NaN` and $\pm\infty$ become `null`, NumPy scalars become Python scalars, timestamps become ISO strings, and an unknown type raises `TypeError` instead of being stringified. DataFrames and Series are stored as type-tagged payloads (values, index, column order and dtype kinds) and rebuilt on load, so a reloaded equity curve equals the original exactly.
- *What is stored.* Monte Carlo runs store the percentile bands and summary but **not** the simulated paths (they can be re-created from the stored seed and parameters). Anomaly runs store the flagged table, not every row's features.
- *Not stored.* No credentials, API keys or personal data. The default file is `data/processed/quantedge.db` (git-ignored) and can be overridden with the argument or `QUANTEDGE_DB_PATH`.

## 16. Strategy Comparison & Application Conventions

**Comparison (`strategies/comparison.py`).** `compare_strategies` runs the Section 8 backtester once per strategy with *identical* prices, weights, `cost_bps`, initial capital and risk-free rate, so any difference between rows comes only from the strategy's windows and lag. The table has one row per strategy (in the order supplied) followed by the Buy & Hold benchmark, which is the same for every run (tested). Each strategy row equals a stand-alone `run_backtest` call exactly (tested). Benchmark cells for trade-based quantities (`n_trades`, `win_rate`, `total_cost_drag`, `annualised_turnover`) are `NaN` because buy-and-hold has no trades; its exposure is 1.

- *No optimisation, no ranking.* Strategies are supplied by the caller. The presets in `config.COMPARISON_PRESETS` (20/50 and 50/200, each at lag 1 and lag 2) are conventional pairs fixed in advance and were not tuned on the sample data. The module never searches over windows, never sorts rows by a metric and never labels a "best" strategy.
- *Selection bias.* Whenever more than one strategy is compared, the result carries a warning that the best-looking setting in-sample is biased upward. On the bundled sample, 20/50 with lag 2 happens to finish ahead of lag 1 although lag 2 is the more conservative execution assumption; that gap is noise, not a rule.
- *Limits.* Between 1 and `MAX_COMPARED_STRATEGIES` (7) strategies, so the equity chart (7 strategies plus the benchmark) stays within the 8-colour palette. Names must be unique and non-empty, `Buy and hold` is reserved, and two strategies with identical windows and lag are rejected because a duplicate adds no information. A failing backtest (for example a history shorter than `long_window + 2` rows) is reported with the name of the strategy that failed.
- *Same dates for all.* Long-window strategies are flat during their warm-up. They are measured over the same dates as the others rather than from their own first signal, so the comparison is like for like.
- Mandatory disclaimer: "Backtest on historical data; past performance does not guarantee future results. Strategies were fixed in advance, not optimised, and are not ranked."

**Application (`app.py`, `app_pages/`).** The Streamlit pages only collect inputs, call the engine and draw results with `visualization`; they contain no financial formulas.

- *Weights.* "Equal weight" is computed in code as $1/n$. "Custom (%)" takes percentages that must add up to 100% within 1e-6 percentage points; otherwise the analysis pages are blocked with an error. Weights are never silently renormalised.
- *Results survive reruns, but never go stale.* A computed result is stored together with a signature of every input that affects it (data, weights, mode, capital, risk-free rate and the page's own settings). If any of them changes, the old result is hidden and the page asks for a new run.
- *Saving.* A result is saved under the portfolio named in the sidebar. If that name already exists with the same weights, mode and capital it is reused; if it exists with different settings the save is refused, so runs saved earlier are never silently re-attached to a portfolio they were not computed for.
- *Errors.* Input problems raised by the engine are shown as messages and the app stays usable. A failed Yahoo Finance download or an unreadable CSV is reported in the sidebar.
- *Sample data.* The bundled sample is hindsight-selected and the Overview page says so.
