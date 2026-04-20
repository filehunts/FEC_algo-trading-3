from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_sharpe_ratio(returns: pd.Series, trading_days: int = 252) -> float:
    """Compute annualized Sharpe ratio from daily returns."""
    volatility = returns.std(ddof=0)
    if volatility == 0 or np.isnan(volatility):
        return np.nan
    return np.sqrt(trading_days) * returns.mean() / volatility


def annualized_volatility(returns: pd.Series, trading_days: int = 252) -> float:
    """Compute annualized volatility from daily returns."""
    return returns.std(ddof=0) * np.sqrt(trading_days)


def max_drawdown(cumulative: pd.Series) -> float:
    """Compute maximum drawdown from a cumulative return index."""
    running_peak = cumulative.cummax()
    drawdown = cumulative / running_peak - 1.0
    return drawdown.min()


def total_return(cumulative: pd.Series) -> float:
    """Compute total return from a cumulative return index."""
    return cumulative.iloc[-1] - 1.0


def _apply_strategy_order(
    table: pd.DataFrame, strategy_order: list[str] | None = None
) -> pd.DataFrame:
    """Apply a stable report-friendly strategy ordering."""
    if strategy_order is None:
        return table.reset_index(drop=True)

    order_map = {name: idx for idx, name in enumerate(strategy_order)}
    ordered = table.assign(_order=table["Strategy"].map(order_map)).sort_values(
        ["_order", "Strategy"]
    )
    return ordered.drop(columns="_order").reset_index(drop=True)


def performance_table(
    backtest_results: dict[str, dict[str, pd.Series | pd.DataFrame]],
    cumulative_returns_map: dict[str, pd.Series],
    trading_days: int = 252,
    strategy_order: list[str] | None = None,
) -> pd.DataFrame:
    """Build a performance summary table for multiple strategies."""
    rows = []
    for name, result in backtest_results.items():
        returns = result["returns"]
        turnover = result["turnover"]
        position_changes = result["position_changes"]
        cumulative = cumulative_returns_map[name]
        rows.append(
            {
                "Strategy": name,
                "Total Return": total_return(cumulative),
                "Annualized Sharpe Ratio": annualized_sharpe_ratio(returns, trading_days),
                "Annualized Volatility": annualized_volatility(returns, trading_days),
                "Max Drawdown": max_drawdown(cumulative),
                "Average Daily Return": returns.mean(),
                "Turnover": turnover.mean(),
                "Number of Trades / Position Changes": int(position_changes.sum()),
            }
        )

    table = pd.DataFrame(rows)
    return _apply_strategy_order(table, strategy_order)


def turnover_summary_table(
    backtest_results: dict[str, dict[str, pd.Series | pd.DataFrame]],
    strategy_order: list[str] | None = None,
) -> pd.DataFrame:
    """Build a compact turnover and trade count table."""
    rows = []
    for name, result in backtest_results.items():
        rows.append(
            {
                "Strategy": name,
                "Turnover": result["turnover"].mean(),
                "Number of Trades": int(result["position_changes"].sum()),
            }
        )

    return _apply_strategy_order(pd.DataFrame(rows), strategy_order)


def format_report_table(
    table: pd.DataFrame,
    percentage_columns: list[str] | None = None,
    decimal_columns: list[str] | None = None,
    integer_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Format a report table for clean console and CSV presentation."""
    formatted = table.copy()
    percentage_columns = percentage_columns or []
    decimal_columns = decimal_columns or []
    integer_columns = integer_columns or []

    for column in percentage_columns:
        formatted[column] = formatted[column].map(lambda x: f"{x:.2%}")

    for column in decimal_columns:
        formatted[column] = formatted[column].map(lambda x: f"{x:.2f}")

    for column in integer_columns:
        formatted[column] = formatted[column].map(lambda x: f"{int(x)}")

    return formatted
