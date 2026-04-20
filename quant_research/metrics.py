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


def performance_table(
    backtest_results: dict[str, dict[str, pd.Series | pd.DataFrame]],
    cumulative_returns_map: dict[str, pd.Series],
    trading_days: int = 252,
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

    table = pd.DataFrame(rows).set_index("Strategy")
    return table.sort_values("Annualized Sharpe Ratio", ascending=False)


def format_performance_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Format the summary table for console output."""
    formatted = summary.copy()
    percentage_columns = [
        "Total Return",
        "Annualized Volatility",
        "Max Drawdown",
        "Average Daily Return",
        "Turnover",
    ]

    for column in percentage_columns:
        formatted[column] = formatted[column].map(lambda x: f"{x:.2%}")

    formatted["Annualized Sharpe Ratio"] = formatted["Annualized Sharpe Ratio"].map(
        lambda x: f"{x:.2f}"
    )
    formatted["Number of Trades / Position Changes"] = formatted[
        "Number of Trades / Position Changes"
    ].map(lambda x: f"{int(x)}")
    return formatted
