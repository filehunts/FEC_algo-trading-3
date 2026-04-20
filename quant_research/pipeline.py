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
    STRATEGY_ORDER,
    TRANSACTION_COST_SENSITIVITY,
    TRADING_DAYS,
    TRANSACTION_COST_RATE,
    UNIVERSE,
)
from quant_research.data import compute_daily_returns, download_adjusted_close
from quant_research.metrics import (
    format_report_table,
    performance_table,
    turnover_summary_table,
)
from quant_research.plots import plot_research_outputs
from quant_research.strategies import (
    build_dc_signals,
    build_multi_threshold_dc_signals,
    build_time_series_momentum_signals,
)


def _build_signal_map(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create the reusable signal set for the active strategies."""
    return {
        "Time-Series Momentum": build_time_series_momentum_signals(
            prices, MOMENTUM_LOOKBACK
        ),
        "Directional Change": build_dc_signals(prices, DC_THRESHOLD),
        "Multi-Threshold DC": build_multi_threshold_dc_signals(
            prices, DC_THRESHOLD_WEIGHTS
        ),
    }


def _run_backtests(
    asset_returns: pd.DataFrame,
    signal_map: dict[str, pd.DataFrame],
    cost_rate: float,
) -> dict[str, dict[str, pd.Series | pd.DataFrame]]:
    """Run the strategy set under a single transaction cost assumption."""
    backtest_results = {"Buy & Hold": buy_and_hold_backtest(asset_returns)}
    for strategy_name, signals in signal_map.items():
        backtest_results[strategy_name] = backtest_signal_strategy(
            asset_returns, signals, cost_rate
        )
    return backtest_results


def _build_cost_sensitivity_table(
    asset_returns: pd.DataFrame, signal_map: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Cost sensitivity shows whether the strategy ranking survives more realistic
    trading frictions rather than depending on one optimistic fee assumption.
    """
    strategy_order = {
        "Time-Series Momentum": 0,
        "Directional Change": 1,
        "Multi-Threshold DC": 2,
    }
    rows = []
    for cost_rate in TRANSACTION_COST_SENSITIVITY:
        scenario_results = _run_backtests(asset_returns, signal_map, cost_rate)
        for strategy_name in (
            "Time-Series Momentum",
            "Directional Change",
            "Multi-Threshold DC",
        ):
            result = scenario_results[strategy_name]
            cumulative = cumulative_returns(result["returns"])
            rows.append(
                {
                    "Strategy": strategy_name,
                    "Transaction Cost Rate": cost_rate,
                    "Total Return": cumulative.iloc[-1] - 1.0,
                    "Annualized Sharpe Ratio": performance_table(
                        {strategy_name: result},
                        {strategy_name: cumulative},
                        TRADING_DAYS,
                    ).iloc[0]["Annualized Sharpe Ratio"],
                    "Turnover": result["turnover"].mean(),
                }
            )

    sensitivity = pd.DataFrame(rows)
    sensitivity["_order"] = sensitivity["Strategy"].map(strategy_order)
    return sensitivity.sort_values(["_order", "Transaction Cost Rate"]).drop(
        columns="_order"
    ).reset_index(drop=True)


def _build_backtest_suite() -> dict[str, object]:
    """Build the full research result package."""
    prices = download_adjusted_close(UNIVERSE, START_DATE, END_DATE)
    returns = compute_daily_returns(prices)
    signal_map = _build_signal_map(prices)
    backtest_results = _run_backtests(returns, signal_map, TRANSACTION_COST_RATE)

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
    summary = performance_table(
        backtest_results, cumulative_map, TRADING_DAYS, STRATEGY_ORDER
    )
    turnover_summary = turnover_summary_table(backtest_results, STRATEGY_ORDER)
    cost_sensitivity = _build_cost_sensitivity_table(returns, signal_map)

    return {
        "prices": prices,
        "asset_returns": returns,
        "daily_returns": daily_returns,
        "summary": summary,
        "turnover_summary": turnover_summary,
        "cost_sensitivity": cost_sensitivity,
        "cumulative_map": cumulative_map,
        "drawdown_map": drawdown_map,
        "backtest_results": backtest_results,
    }


def _format_performance_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Format the main strategy summary for reporting."""
    return format_report_table(
        summary,
        percentage_columns=[
            "Total Return",
            "Annualized Volatility",
            "Max Drawdown",
            "Average Daily Return",
            "Turnover",
        ],
        decimal_columns=["Annualized Sharpe Ratio"],
        integer_columns=["Number of Trades / Position Changes"],
    )


def _format_turnover_summary(turnover_summary: pd.DataFrame) -> pd.DataFrame:
    """Format the turnover comparison table for reporting."""
    return format_report_table(
        turnover_summary,
        percentage_columns=["Turnover"],
        integer_columns=["Number of Trades"],
    )


def _format_cost_sensitivity(cost_sensitivity: pd.DataFrame) -> pd.DataFrame:
    """Format the transaction cost sensitivity table for reporting."""
    formatted = format_report_table(
        cost_sensitivity,
        percentage_columns=["Transaction Cost Rate", "Total Return", "Turnover"],
        decimal_columns=["Annualized Sharpe Ratio"],
    )
    formatted["Transaction Cost (bps)"] = (
        cost_sensitivity["Transaction Cost Rate"] * 10000
    ).map(lambda x: f"{x:.0f}")
    ordered_columns = [
        "Strategy",
        "Transaction Cost (bps)",
        "Transaction Cost Rate",
        "Total Return",
        "Annualized Sharpe Ratio",
        "Turnover",
    ]
    return formatted[ordered_columns]


def _export_research_outputs(
    summary: pd.DataFrame,
    turnover_summary: pd.DataFrame,
    cost_sensitivity: pd.DataFrame,
    daily_returns: pd.DataFrame,
    cumulative_map: dict[str, pd.Series],
    drawdown_map: dict[str, pd.Series],
    output_dir: str,
) -> dict[str, str]:
    """Persist tables and charts for the research package."""
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "performance_summary.csv"
    turnover_summary_path = output_root / "turnover_summary.csv"
    cost_sensitivity_path = output_root / "cost_sensitivity.csv"
    daily_returns_path = output_root / "strategy_daily_returns.csv"

    _format_performance_summary(summary).to_csv(summary_path, index=False)
    _format_turnover_summary(turnover_summary).to_csv(turnover_summary_path, index=False)
    _format_cost_sensitivity(cost_sensitivity).to_csv(cost_sensitivity_path, index=False)
    daily_returns.to_csv(daily_returns_path, index_label="Date")

    plot_paths = plot_research_outputs(
        cumulative_returns_map=cumulative_map,
        drawdowns_map=drawdown_map,
        turnover_summary=turnover_summary,
        cost_sensitivity=cost_sensitivity,
        output_dir=output_dir,
    )
    return {
        "performance_summary": str(summary_path),
        "turnover_summary": str(turnover_summary_path),
        "cost_sensitivity": str(cost_sensitivity_path),
        "strategy_daily_returns": str(daily_returns_path),
        **plot_paths,
    }


def run_research_pipeline() -> None:
    """Run the full strategy comparison workflow."""
    outputs = _build_backtest_suite()
    summary = outputs["summary"]
    turnover_summary = outputs["turnover_summary"]
    cost_sensitivity = outputs["cost_sensitivity"]
    export_paths = _export_research_outputs(
        summary=summary,
        turnover_summary=turnover_summary,
        cost_sensitivity=cost_sensitivity,
        daily_returns=outputs["daily_returns"],
        cumulative_map=outputs["cumulative_map"],
        drawdown_map=outputs["drawdown_map"],
        output_dir=OUTPUT_DIR,
    )

    print("\nPerformance Comparison\n")
    print(_format_performance_summary(summary).to_string(index=False))

    print("\nTurnover Comparison\n")
    print(_format_turnover_summary(turnover_summary).to_string(index=False))

    print("\nTransaction Cost Sensitivity\n")
    print(_format_cost_sensitivity(cost_sensitivity).to_string(index=False))

    print("\nSaved research outputs")
    for label, path in export_paths.items():
        print(f"{label}: {path}")


def build_research_outputs() -> dict[str, object]:
    """Expose tabular and timeseries outputs for downstream use or testing."""
    return _build_backtest_suite()
