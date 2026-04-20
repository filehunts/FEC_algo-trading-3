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

The script downloads daily market data for `SPY`, `QQQ`, `TLT`, and `GLD`, builds signals, runs backtests, prints report-ready summary tables, and saves a research output package.

It also saves a research package to `outputs/` containing:

- `performance_summary.csv`
- `turnover_summary.csv`
- `cost_sensitivity.csv`
- `strategy_daily_returns.csv`
- `cumulative_returns.png`
- `drawdowns.png`
- `turnover_comparison.png`
- `trade_count_comparison.png`
- `cost_sensitivity.png`
