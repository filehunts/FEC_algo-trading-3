from __future__ import annotations

import pandas as pd


def equal_weighted_portfolio_returns(
    asset_returns: pd.DataFrame, signals: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Convert asset-level signals into a lagged equal-weighted portfolio return series.
    """
    lagged_positions = signals.shift(1).fillna(0.0)
    strategy_asset_returns = lagged_positions * asset_returns
    portfolio_returns = strategy_asset_returns.mean(axis=1)
    return portfolio_returns, lagged_positions


def buy_and_hold_returns(asset_returns: pd.DataFrame) -> pd.Series:
    """Equal-weighted buy-and-hold baseline across assets."""
    return asset_returns.mean(axis=1)


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Convert daily returns into a cumulative return index."""
    return (1.0 + returns).cumprod()


def drawdown_series(cumulative: pd.Series) -> pd.Series:
    """Compute drawdown from a cumulative return index."""
    running_peak = cumulative.cummax()
    return cumulative / running_peak - 1.0
