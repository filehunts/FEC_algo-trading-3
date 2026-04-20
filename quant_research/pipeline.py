from __future__ import annotations

import pandas as pd

from quant_research.backtest import (
    buy_and_hold_returns,
    cumulative_returns,
    drawdown_series,
    equal_weighted_portfolio_returns,
)
from quant_research.config import (
    DC_MULTI_THRESHOLDS,
    DC_THRESHOLD,
    END_DATE,
    MOMENTUM_LOOKBACK,
    START_DATE,
    TRADING_DAYS,
    UNIVERSE,
)
from quant_research.data import compute_daily_returns, download_adjusted_close
from quant_research.metrics import performance_table
from quant_research.plots import plot_strategy_comparison
from quant_research.strategies import (
    build_dc_signals,
    build_multi_threshold_dc_signals,
    build_time_series_momentum_signals,
)


def run_research_pipeline() -> None:
    """Run the full strategy comparison workflow."""
    prices = download_adjusted_close(UNIVERSE, START_DATE, END_DATE)
    returns = compute_daily_returns(prices)

    momentum_signals = build_time_series_momentum_signals(prices, MOMENTUM_LOOKBACK)
    momentum_returns, _ = equal_weighted_portfolio_returns(returns, momentum_signals)

    dc_signals = build_dc_signals(prices, DC_THRESHOLD)
    dc_returns, _ = equal_weighted_portfolio_returns(returns, dc_signals)

    multi_dc_signals = build_multi_threshold_dc_signals(prices, DC_MULTI_THRESHOLDS)
    multi_dc_returns, _ = equal_weighted_portfolio_returns(returns, multi_dc_signals)

    baseline_returns = buy_and_hold_returns(returns)

    strategy_returns = {
        "Time-Series Momentum": momentum_returns,
        "Directional Change": dc_returns,
        "Multi-Threshold DC": multi_dc_returns,
        "Buy & Hold": baseline_returns,
    }

    cumulative_map = {
        name: cumulative_returns(series) for name, series in strategy_returns.items()
    }
    drawdown_map = {
        name: drawdown_series(series) for name, series in cumulative_map.items()
    }

    summary = performance_table(strategy_returns, cumulative_map)
    print("\nPerformance Comparison\n")
    formatted = summary.copy()
    formatted["Total Return"] = formatted["Total Return"].map(lambda x: f"{x:.2%}")
    formatted["Annualized Sharpe"] = formatted["Annualized Sharpe"].map(
        lambda x: f"{x:.2f}"
    )
    formatted["Annualized Volatility"] = formatted["Annualized Volatility"].map(
        lambda x: f"{x:.2%}"
    )
    formatted["Max Drawdown"] = formatted["Max Drawdown"].map(lambda x: f"{x:.2%}")
    print(formatted)

    chart_path = plot_strategy_comparison(cumulative_map, drawdown_map)
    if chart_path:
        print(f"\nSaved plot to: {chart_path}")


def build_research_outputs() -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.Series]]:
    """Expose tabular and timeseries outputs for downstream use or testing."""
    prices = download_adjusted_close(UNIVERSE, START_DATE, END_DATE)
    returns = compute_daily_returns(prices)

    momentum_returns, _ = equal_weighted_portfolio_returns(
        returns, build_time_series_momentum_signals(prices, MOMENTUM_LOOKBACK)
    )
    dc_returns, _ = equal_weighted_portfolio_returns(
        returns, build_dc_signals(prices, DC_THRESHOLD)
    )
    multi_dc_returns, _ = equal_weighted_portfolio_returns(
        returns, build_multi_threshold_dc_signals(prices, DC_MULTI_THRESHOLDS)
    )
    baseline_returns = buy_and_hold_returns(returns)

    strategy_returns = {
        "Time-Series Momentum": momentum_returns,
        "Directional Change": dc_returns,
        "Multi-Threshold DC": multi_dc_returns,
        "Buy & Hold": baseline_returns,
    }
    cumulative_map = {
        name: cumulative_returns(series) for name, series in strategy_returns.items()
    }
    drawdown_map = {
        name: drawdown_series(series) for name, series in cumulative_map.items()
    }
    return performance_table(strategy_returns, cumulative_map), cumulative_map, drawdown_map
