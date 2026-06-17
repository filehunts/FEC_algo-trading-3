<div align="center">

# 📈 Directional Change vs. Momentum

**A reproducible quant-research pipeline comparing event-based and trend-following signals across a multi-asset ETF universe.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-compute-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-charts-11557C)

</div>

---

## Overview

This project backtests and compares three signal-construction approaches against a
buy-and-hold benchmark on a daily, multi-asset ETF universe (`SPY`, `QQQ`, `TLT`, `GLD`)
from 2010 to today. The goal is to test whether **event-based Directional Change (DC)**
signals can rival classic **time-series momentum**, and whether the strategy ranking
survives realistic trading costs.

| Strategy | Idea |
| --- | --- |
| **Buy & Hold** | Equal-capital benchmark, no rebalancing. |
| **Time-Series Momentum** | Long/short based on the sign of trailing 12-month returns. |
| **Directional Change** | Event-based regime detection — flips state only after price reverses by a fixed threshold. |
| **Multi-Threshold DC** | Weighted vote across several DC thresholds for a smoother regime signal. |

> 📄 The full write-up with methodology and discussion lives in [`docs/FEC_Writeup.pdf`](docs/FEC_Writeup.pdf).

---

## Results

Backtest over the full sample with a 5 bps per-unit-turnover transaction cost:

| Strategy | Total Return | Sharpe | Volatility | Max Drawdown | Turnover | Trades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Buy & Hold** | **649.70%** | **1.01** | 13.17% | −29.65% | 0.00% | 0 |
| Time-Series Momentum | 76.62% | 0.41 | 9.78% | −27.36% | 3.73% | 308 |
| Directional Change | −64.92% | −0.54 | 10.90% | −69.27% | 18.85% | 1,540 |
| Multi-Threshold DC | −70.59% | −0.63 | 10.94% | −74.50% | 22.56% | 1,849 |

**Takeaways**

- **Buy & Hold dominates** this universe and sample — a strong reminder of how hard it is to beat a diversified long-only portfolio in a secular bull market.
- **Time-series momentum** is the best active strategy: lower volatility and drawdown than the DC variants, with far lower turnover.
- **Directional Change strategies churn** (15–23% daily turnover) and their edge is fully eroded by costs — see the sensitivity analysis below.

<div align="center">

| Cumulative Returns | Drawdowns |
| :---: | :---: |
| ![Cumulative returns by strategy](outputs/cumulative_returns.png) | ![Drawdowns by strategy](outputs/drawdowns.png) |

| Transaction-Cost Sensitivity | Turnover |
| :---: | :---: |
| ![Cost sensitivity](outputs/cost_sensitivity.png) | ![Turnover by strategy](outputs/turnover_comparison.png) |

</div>

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python main.py
```

The script downloads daily adjusted-close data, builds signals, runs the backtests,
prints report-ready summary tables to the console, and writes a full research package
to `outputs/`.

---

## Project Structure

```
FEC_algo-trading-3/
├── main.py                  # Entry point — runs the full pipeline
├── requirements.txt
├── quant_research/          # Core research package
│   ├── config.py            # Universe, dates, thresholds, cost assumptions
│   ├── data.py              # Price download & return computation
│   ├── strategies.py        # Momentum & Directional Change signal construction
│   ├── backtest.py          # Position sizing, turnover & cost-aware backtesting
│   ├── metrics.py           # Sharpe, volatility, drawdown & summary tables
│   ├── plots.py             # Report-ready chart generation
│   └── pipeline.py          # Orchestrates data → signals → backtest → outputs
├── outputs/                 # Generated tables (.csv) and charts (.png)
└── docs/
    └── FEC_Writeup.pdf      # Full research write-up
```

---

## Methodology

- **Signals** are computed on prices, then **lagged one day** before being traded, so each
  day's return uses only prior-day information (no look-ahead bias).
- **Positions** are normalized so gross active exposure sums to one, making strategies
  comparable on a like-for-like risk basis.
- **Transaction costs** are charged proportional to daily turnover. A sensitivity sweep
  (0 / 5 / 10 bps) checks whether the strategy ranking is robust to friction.
- **Directional Change** detects regime flips only after price reverses by a fixed
  threshold from a running extreme, carrying the trend forward until the next reversal.

### Configuration

All knobs live in [`quant_research/config.py`](quant_research/config.py):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `UNIVERSE` | `SPY, QQQ, TLT, GLD` | Traded ETFs |
| `START_DATE` | `2010-01-01` | Backtest start |
| `MOMENTUM_LOOKBACK` | `252` | Momentum lookback (trading days) |
| `DC_THRESHOLD` | `0.02` | Directional Change reversal threshold |
| `DC_THRESHOLD_WEIGHTS` | `{0.01: 0.5, 0.02: 0.3, 0.03: 0.2}` | Multi-threshold DC vote weights |
| `TRANSACTION_COST_RATE` | `0.0005` | Headline cost (5 bps) |
| `TRANSACTION_COST_SENSITIVITY` | `[0.0, 0.0005, 0.0010]` | Cost sweep |

---

## Output Package

Running `python main.py` regenerates everything in `outputs/`:

| File | Description |
| --- | --- |
| `performance_summary.csv` | Headline metrics for every strategy |
| `turnover_summary.csv` | Turnover and trade counts |
| `cost_sensitivity.csv` | Returns & Sharpe across cost assumptions |
| `strategy_daily_returns.csv` | Daily return series per strategy |
| `cumulative_returns.png` | Growth of $1 by strategy |
| `drawdowns.png` | Drawdown paths |
| `turnover_comparison.png` | Turnover bar chart |
| `trade_count_comparison.png` | Trade-count bar chart |
| `cost_sensitivity.png` | Total return vs. transaction cost |

> Numbers in this README reflect a committed run; they will shift slightly as new market data arrives.
