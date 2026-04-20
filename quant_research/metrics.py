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
    strategy_returns: dict[str, pd.Series], cumulative_returns_map: dict[str, pd.Series]
) -> pd.DataFrame:
    """Build a performance summary table for multiple strategies."""
    rows = []
    for name, returns in strategy_returns.items():
        cumulative = cumulative_returns_map[name]
        rows.append(
            {
                "Strategy": name,
                "Total Return": total_return(cumulative),
                "Annualized Sharpe": annualized_sharpe_ratio(returns),
                "Annualized Volatility": annualized_volatility(returns),
                "Max Drawdown": max_drawdown(cumulative),
            }
        )

    table = pd.DataFrame(rows).set_index("Strategy")
    return table.sort_values("Annualized Sharpe", ascending=False)
