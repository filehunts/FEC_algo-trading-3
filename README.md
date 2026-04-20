# FEC_algo-trading-3

Quant research pipeline comparing:

- Time-Series Momentum
- Event-Based Directional Change
- Multi-threshold Directional Change extension

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script downloads daily market data for `SPY`, `QQQ`, `TLT`, and `GLD`, builds signals, runs backtests, prints a performance table, and plots cumulative returns plus drawdowns.

It also saves a research package to `output/` containing:

- `performance_summary.csv`
- `strategy_daily_returns.csv`
- `cumulative_returns.png`
- `drawdowns.png`
