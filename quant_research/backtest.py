from __future__ import annotations

import numpy as np
import pandas as pd


def _normalize_active_positions(positions: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize positions so active exposures sum to one in absolute value.
    """
    gross_exposure = positions.abs().sum(axis=1)
    return positions.div(gross_exposure.replace(0.0, np.nan), axis=0).fillna(0.0)


def backtest_signal_strategy(
    asset_returns: pd.DataFrame, signals: pd.DataFrame, cost_rate: float
) -> dict[str, pd.Series | pd.DataFrame]:
    """
    Backtest a signal-driven strategy with lagged normalized weights and costs.
    """
    aligned_returns = asset_returns.reindex_like(signals).fillna(0.0)

    # Shift signals by one period so today's return uses yesterday's information only.
    lagged_signals = signals.shift(1).fillna(0.0)

    # Normalize active positions so the portfolio scales by actual active exposure.
    normalized_positions = _normalize_active_positions(lagged_signals)
    gross_returns = (normalized_positions * aligned_returns).sum(axis=1)

    previous_positions = normalized_positions.shift(1).fillna(0.0)

    # Turnover measures how much the normalized portfolio weights change day to day.
    turnover = (normalized_positions - previous_positions).abs().sum(axis=1)

    # Transaction costs are charged in proportion to daily turnover.
    transaction_costs = turnover * cost_rate
    net_returns = gross_returns - transaction_costs

    previous_signals = lagged_signals.shift(1).fillna(0.0)
    # Trade count is the number of asset-level position changes observed each day.
    position_changes = (
        lagged_signals.sub(previous_signals).abs().gt(0.0).sum(axis=1).astype(int)
    )

    return {
        "signals": signals,
        "lagged_signals": lagged_signals,
        "positions": normalized_positions,
        "gross_returns": gross_returns,
        "returns": net_returns,
        "turnover": turnover,
        "transaction_costs": transaction_costs,
        "position_changes": position_changes,
    }


def buy_and_hold_backtest(asset_returns: pd.DataFrame) -> dict[str, pd.Series | pd.DataFrame]:
    """Run a static equal-capital buy-and-hold benchmark without rebalancing costs."""
    asset_growth = (1.0 + asset_returns).cumprod()
    portfolio_value = asset_growth.mean(axis=1)
    portfolio_returns = portfolio_value.pct_change(fill_method=None).fillna(0.0)
    drifting_weights = asset_growth.div(asset_growth.sum(axis=1), axis=0).fillna(0.0)
    zeros = pd.Series(0.0, index=asset_returns.index)
    no_changes = pd.Series(0, index=asset_returns.index, dtype=int)

    return {
        "signals": pd.DataFrame(1.0, index=asset_returns.index, columns=asset_returns.columns),
        "lagged_signals": pd.DataFrame(
            1.0, index=asset_returns.index, columns=asset_returns.columns
        ),
        "positions": drifting_weights,
        "gross_returns": portfolio_returns,
        "returns": portfolio_returns,
        "turnover": zeros,
        "transaction_costs": zeros,
        "position_changes": no_changes,
    }


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Convert daily returns into a cumulative return index."""
    return (1.0 + returns).cumprod()


def drawdown_series(cumulative: pd.Series) -> pd.Series:
    """Compute drawdown from a cumulative return index."""
    # Drawdown compares the portfolio to its own running peak over time.
    running_peak = cumulative.cummax()
    return cumulative / running_peak - 1.0
