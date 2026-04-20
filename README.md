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

## Programmatic usage

You can also run the pipeline with a typed configuration object:

```python
from quant_research.config import ResearchConfig
from quant_research.pipeline import build_research_outputs

config = ResearchConfig(
    universe=["SPY", "QQQ"],
    start_date="2015-01-01",
    momentum_lookback=126,
    dc_threshold=0.015,
    dc_multi_thresholds=[0.01, 0.015, 0.02],
)
summary, cumulative_map, drawdown_map = build_research_outputs(config=config)
```
