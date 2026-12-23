# QuantEdge Known Limitations

This document records methodological, data, and engineering limitations of
QuantEdge so users interpret results accurately.

## Data Limitations

1. **Survivorship Bias:** Sample tickers (`AAPL`, `MSFT`, `GOOGL`, `NVDA`, `SPY`)
   and typical user-selected universes consist of surviving, successful companies.
   Delisted, bankrupt, or merged firms are absent, biasing historical returns upward.
   **Hindsight / survivorship bias in the sample universe:** `AAPL`, `MSFT`, `GOOGL`,
   `NVDA`, and `SPY` are well-known ex-post winners (`NVDA` returned about 30x over
   2020–2025). Backtest and buy-and-hold results on this sample must not be read as
   evidence that any strategy works.
2. **Data Vendor Revisions:** Free endpoints such as `yfinance` may retroactively
   revise adjusted prices, contain occasional missing bars, or exhibit unadjusted
   corporate-action glitches. Validation checks flag suspicious moves (`|return| > 40%`),
   but cannot guarantee vendor accuracy.
3. **Calendar & Timezone Differences:** Mixing assets traded on different exchanges
   or asset classes (e.g., equities vs. crypto) causes misaligned trading calendars.
   Inner alignment / dropping rows after capped forward-fill can discard valid dates.
4. **Look-Ahead Risk in Dividends/Adjustments:** Adjusted closes incorporate
   historical splits and dividends retroactively; while standard for total-return
   analysis, they do not reflect the exact cash-flow timing of live dividend reinvestment.

## Execution & Market Microstructure Limitations

5. **No Slippage or Market Impact Model:** Backtests model costs strictly as a flat
   proportional fee (`TRANSACTION_COST_BPS`). Real execution incurs bid-ask spreads,
   slippage, partial fills, and price impact proportional to trade size and liquidity.
6. **No Liquidity, Shorting, or Margin Constraints:** v1 assumes infinite liquidity,
   fractional shares, long-only portfolios (no shorting or leverage), and ignores
   borrowing costs, taxes, and lot-size constraints.
7. **Close-to-Close Execution Assumption (Optimistic Lag 1):** Same-close execution (`execution_lag=1`) assumes signals generated from close `t` execute instantaneously at close `t` (earning return from `t` to `t+1`), ignoring overnight gaps or order-routing latency. `execution_lag=2` models a more conservative next-close fill.
8. **Backtester Simplifications:**
   - **Cash earns 0%:** uninvested (flat) capital accrues zero risk-free interest.
   - **Fixed bps cost only:** transaction costs are a flat proportional fee (`TRANSACTION_COST_BPS`); there is no slippage, bid-ask spread, or market-impact model.
   - **Frictionless daily rebalance to target weights:** multi-asset strategy portfolios restore target weights daily with zero extra cross-asset rebalancing cost.
   - **Long/flat only:** no short selling, leverage, or position sizing beyond target weights.
   - **Unoptimised default parameters:** the default `20/50` moving-average windows are fixed and not optimised. Any later parameter sweep is strictly **in-sample** and must be reported as such to guard against overfitting.
   - **Single-period sample limitation:** a single backtest period on hindsight-selected assets (`AAPL`, `MSFT`, `GOOGL`, `NVDA`, `SPY`) proves nothing about future or out-of-sample strategy performance.
   - **Trade-level metric caveat:** `win_rate` and `profit_factor` are computed from unweighted per-trade compounded percentage returns across assets. They are not capital-weighted and can look strong while the strategy trails buy-and-hold (on the sample, profit factor about 3.0 with CAGR about 15 points below benchmark). Always read them next to the equity curve and risk report.

## Statistical & Modelling Limitations

8. **Normality & Constant-Parameter Assumptions in GBM:** Geometric Brownian Motion
   (Monte Carlo) assumes i.i.d. log-normal returns with constant drift and volatility.
   Real asset returns exhibit fat tails (kurtosis), negative skewness, volatility
   clustering, jumps, and regime shifts.
9. **In-Sample Parameter Estimation & Overfitting:** Mean returns, covariances,
   optimised weights, and strategy parameters estimated on historical data are subject
   to severe estimation error and in-sample overfitting. Expected returns are
   notoriously noisy relative to covariances.
10. **Historical VaR/CVaR Tail Risk:** 1-day historical VaR/CVaR cannot anticipate
    unprecedented tail events absent from the sample window and becomes unreliable
    when `N < 252`.
11. **Descriptive Anomaly Detection:** Isolation Forest flags statistically unusual
    observations relative to the fitted sample distribution; it does **not** predict
    crashes, distinguish benign news shocks from regime breaks, or prove causation.
12. **Static Correlations:** Diversification metrics and stress tests assume
    relationships that often break down during systemic crises (correlations spike
    toward 1).

13. **Monte Carlo ignores parameter uncertainty:** Simulated terminal-wealth bands treat the
    estimated drift and volatility as known. The annualised drift of a 6-year sample has a
    standard error of roughly 12 percentage points (for about 29% volatility), so the true
    uncertainty is far wider than the simulated 5th to 95th percentile band. The result
    reports a 95% parameter-uncertainty range for the drift next to every simulation.
14. **Historical-drift scenarios are not forecasts:** The sample universe is a hindsight-selected set of
    winners (NVDA returned about 30x over the window), so calibrating GBM on it produces an implied
    expected annual return of about 37%. Such scenarios must never be presented as forecasts. Use the
    explicit expected-return override (for example 8%) for illustrative what-if scenarios.
15. **Portfolio-level simulation:** The simulation models the portfolio's own daily return series as a
    single constant-weight process. It ignores changes in the correlation structure between assets,
    rebalancing costs and any weight drift, and it assumes i.i.d. daily log returns.
16. **Bootstrap mode:** Resampling historical log returns i.i.d. preserves the empirical tail shape
    but destroys volatility clustering and autocorrelation, and it can only reproduce moves that occurred in the sample.

17. **Anomaly flags are set by a parameter, not discovered:** `contamination` fixes the share of days
    flagged (about 2% by default), and pure random noise is flagged at the same rate. Because the features
    use rolling windows, flags cluster in consecutive days around one event (about 73% of the flags on the
    sample fall in March and April 2020). The default fit is in-sample, so scores use the whole sample's
    distribution; use `fit_end` for an out-of-sample view. Flags are stable across seeds on the sample
    (26 of 30 appear in all 10 tested seeds) but depend on the window and feature choice.
18. **Beta shocks are linear and market-only:** The market-shock model assumes each asset moves by its
    full-sample beta times the market move, with no alpha, no idiosyncratic risk, no convexity and a
    constant beta. Betas rise toward 1 in crises and the sample betas (for example NVDA at about 1.8)
    understate that. Large shocks extrapolate far outside the data, and an asset hitting the -100% floor
    means the linear model has stopped being meaningful. The betas are also estimated on a window
    dominated by a strong bull market.
19. **Volatility shocks keep the mean:** Scaling deviations around the mean by `k` ignores the link
    between volatility and returns, volatility clustering, and correlation changes, and it makes max
    drawdown extremely sensitive to the multiplier. It is a sensitivity analysis, not a regime forecast.
20. **Historical scenarios are hindsight windows:** The replay windows are market peak-to-trough dates
    chosen after the fact, and the weights are today's weights, so the result says how today's mix would
    have fared in that exact path, not how likely or how deep the next crisis is. The sample assets
    (AAPL, MSFT, GOOGL, NVDA) were survivors that recovered strongly.

21. **Charts are descriptive, not evidence:** A figure shows what the model or the history produced. A smooth
    fan chart or a clean equity curve does not mean the underlying estimate is precise. The sample
    universe is hindsight-selected, so every chart built from it looks better than a live portfolio would.
22. **Stored results are snapshots:** A saved run records the numbers and parameters at the time, not the
    data. Re-running with newer prices gives different numbers. Monte Carlo paths and the full anomaly
    feature table are not stored, only bands, summaries and flagged days.
23. **Local single-file database:** SQLite is used for one user on one machine. There is no authentication,
    encryption or multi-user access control, and a database file should not be treated as a secure store.
    Do not put credentials in labels or parameters.
24. **Stored numbers lose some information:** `NaN` and infinite values are saved as `null` (strict JSON) and
    reload as missing values, so a stored infinity cannot be told apart from a stored `NaN`.

25. **Comparison does not test significance:** The comparison table shows several fixed settings side by side
    on one history. It makes no statement about whether differences are statistically meaningful, and
    comparing more settings makes the best-looking one look better by chance. Do not read the order of rows
    as a ranking.
26. **Comparison runs are not stored:** Strategy comparisons are display-only. Each backtest can be saved
    individually from the Backtest page. Adding a comparison run type would need a database schema change.
27. **Single local session:** The app keeps results in the browser session, so a page reload clears them
    unless they were saved. The SQLite file is shared by every session on the same machine and has no
    login.
28. **Yahoo Finance is an unofficial source:** Downloaded prices can be revised, missing or rate-limited.
    The offline sample or your own CSV is the reproducible option. The app cannot verify uploaded data
    beyond the cleaning rules in Section 11.
29. **The interface was tested headlessly:** The pages are tested with Streamlit's scripted test runner and
    a real server start, which verifies logic and numbers. Layout and chart appearance in a browser at
    different window sizes are not covered by tests.
30. **Saved results on a public host are temporary:** When the app is served from a `*.streamlit.app`
    address, each visitor gets a private in-memory database, so saved runs are invisible to other visitors
    but vanish when the tab is closed or the app restarts. Set `QUANTEDGE_DB_PATH` to force one shared file
    (for a private deployment). Detection uses the request's `Host` header; other public hosts need their
    suffix added to `PUBLIC_HOST_SUFFIXES` in `app_pages/common.py`.

## Scope & Usage Disclaimer

QuantEdge is intended strictly for **education and quantitative research**. It is
not investment advice, and simulated or historical results do not guarantee future
performance.
