# AAPL Trading Strategy Backtester

A small, transparent Python backtester comparing two systematic strategies
against Buy & Hold, on **real Apple (AAPL) daily price data**.

## Question

If I'd traded AAPL with a fixed, predefined rule, how would that have
performed vs. simply holding the stock? Not a prediction tool — a historical
comparison.

## Strategies

| Strategy | Type | Rule |
|---|---|---|
| MA Crossover | Trend-following | Hold while 20-day SMA > 50-day SMA |
| RSI Mean Reversion | Mean-reversion | Enter when 14-day RSI < 30, exit when RSI > 70 |
| Buy & Hold | Benchmark | Buy day 1, hold to the end |

Parameters are fixed, conventional values — not tuned on results.

## Dataset

`data/AAPL.csv` — real Apple daily OHLCV, **2015-12-21 to 2025-12-19** (2,515
trading days, ~10 years).

## Methodology

- **Returns:** `Close(t)/Close(t-1) - 1`.
- **Signal → Position:** every signal is shifted forward one day before use —
  a signal from today's close can only be acted on tomorrow (no look-ahead bias).
- **Transaction costs:** flat 0.05% of position value, charged only on trade days.
- **Split:** chronological 70/30 Development / Out-of-Sample periods (no
  random shuffle — that would leak future data into "training").

## Results (Full Period, after costs)

| Strategy | Total Return | Annualized Return | Volatility | Sharpe | Max Drawdown | Trades | Win Rate |
|---|---|---|---|---|---|---|---|
| Buy & Hold | 1030% | 27.5% | 29.1% | 0.98 | -38.5% | 0 | – |
| MA Crossover | 317% | 15.4% | 20.2% | 0.81 | -29.4% | 28 | 50% |
| RSI Mean Reversion | 276% | 14.2% | 20.5% | 0.75 | -30.2% | 12 | 100% |

Dev / Out-of-Sample tables: `results/development_period_results.csv`,
`results/out_of_sample_results.csv`.

## Key Findings

- **Buy & Hold wins decisively** on AAPL — a decade-long structural bull run
  means staying fully invested captured far more upside than either active
  strategy, on both return and Sharpe ratio.
- **Both active strategies cut volatility and drawdown** meaningfully (~20%
  vol vs. 29%, ~4–9pp shallower max drawdown) by sitting out some downtrends
  — the trade-off is missing large chunks of the rally too.
- **RSI Mean Reversion had a 100% win rate** on completed trades but far
  fewer of them (12 vs 28), and lower total return than MA Crossover —
  a reminder that win rate alone doesn't capture magnitude of gains missed.
- **Out-of-sample, the gap widens further**: Buy & Hold's edge over both
  active strategies is even larger in the final 30% of the data, showing
  no sign the active rules generalize better than simply holding.
- A single strongly trending stock is close to the worst case for
  mean-reversion / trend-filter strategies that sit out part of the trend.

## Limitations

- Past performance ≠ future performance.
- One stock (AAPL) ≠ the whole market — results are stock- and period-specific.
- Transaction costs are a single flat rate; no slippage or market impact.
- Parameters are fixed, not adaptive; no walk-forward re-optimization.
- No position sizing, margin, or portfolio-level risk limits.

## Project Structure

```
project/
├── data/AAPL.csv
├── notebooks/aapl_trading_backtest.ipynb
├── src/{data_loader,indicators,strategies,backtest,metrics}.py
├── results/{charts/, *_results.csv}
└── README.mds
```

## Running It

```bash
pip install -r requirements.txt
jupyter notebook notebooks/aapl_trading_backtest.ipynb
```
