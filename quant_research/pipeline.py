from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant_research.backtest import (
    backtest_signal_strategy,
    buy_and_hold_backtest,
    cumulative_returns,
    drawdown_series,
)
from quant_research.config import (
    DC_THRESHOLD,
    DC_THRESHOLD_WEIGHTS,
    END_DATE,
    MOMENTUM_LOOKBACK,
    OUTPUT_DIR,
    START_DATE,
    TRADING_DAYS,
    TRANSACTION_COST_RATE,
    UNIVERSE,
)
from quant_research.data import compute_daily_returns, download_adjusted_close
from quant_research.metrics import format_performance_table, performance_table
from quant_research.plots import plot_research_outputs
from quant_research.strategies import (
    build_dc_signals,
    build_multi_threshold_dc_signals,
    build_time_series_momentum_signals,
)


def _build_backtest_suite() -> dict[str, object]:
    """Build the full research result package."""
    prices = download_adjusted_close(UNIVERSE, START_DATE, END_DATE)
    returns = compute_daily_returns(prices)

    momentum_signals = build_time_series_momentum_signals(prices, MOMENTUM_LOOKBACK)
    dc_signals = build_dc_signals(prices, DC_THRESHOLD)
    multi_dc_signals = build_multi_threshold_dc_signals(prices, DC_THRESHOLD_WEIGHTS)

    backtest_results = {
        "Time-Series Momentum": backtest_signal_strategy(
            returns, momentum_signals, TRANSACTION_COST_RATE
        ),
        "Directional Change": backtest_signal_strategy(
            returns, dc_signals, TRANSACTION_COST_RATE
        ),
        "Multi-Threshold DC": backtest_signal_strategy(
            returns, multi_dc_signals, TRANSACTION_COST_RATE
        ),
        "Buy & Hold": buy_and_hold_backtest(returns),
    }

    strategy_returns = {
        name: result["returns"] for name, result in backtest_results.items()
    }
    cumulative_map = {
        name: cumulative_returns(series) for name, series in strategy_returns.items()
    }
    drawdown_map = {
        name: drawdown_series(series) for name, series in cumulative_map.items()
    }
    daily_returns = pd.DataFrame(strategy_returns)
    summary = performance_table(backtest_results, cumulative_map, TRADING_DAYS)

    return {
        "prices": prices,
        "asset_returns": returns,
        "daily_returns": daily_returns,
        "summary": summary,
        "cumulative_map": cumulative_map,
        "drawdown_map": drawdown_map,
        "backtest_results": backtest_results,
    }


def _export_research_outputs(
    summary: pd.DataFrame,
    daily_returns: pd.DataFrame,
    cumulative_map: dict[str, pd.Series],
    drawdown_map: dict[str, pd.Series],
    output_dir: str,
) -> dict[str, str]:
    """Persist tables and charts for the research package."""
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "performance_summary.csv"
    daily_returns_path = output_root / "strategy_daily_returns.csv"

    summary.to_csv(summary_path)
    daily_returns.to_csv(daily_returns_path, index_label="Date")

    plot_paths = plot_research_outputs(cumulative_map, drawdown_map, output_dir=output_dir)
    return {
        "performance_summary": str(summary_path),
        "strategy_daily_returns": str(daily_returns_path),
        **plot_paths,
    }


def run_research_pipeline() -> None:
    """Run the full strategy comparison workflow."""
    outputs = _build_backtest_suite()
    summary = outputs["summary"]
    export_paths = _export_research_outputs(
        summary=summary,
        daily_returns=outputs["daily_returns"],
        cumulative_map=outputs["cumulative_map"],
        drawdown_map=outputs["drawdown_map"],
        output_dir=OUTPUT_DIR,
    )

    print("\nPerformance Comparison\n")
    print(format_performance_table(summary).to_string())

    print("\nSaved research outputs")
    for label, path in export_paths.items():
        print(f"{label}: {path}")


def build_research_outputs() -> dict[str, object]:
    """Expose tabular and timeseries outputs for downstream use or testing."""
    return _build_backtest_suite()
