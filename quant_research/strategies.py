from __future__ import annotations

import numpy as np
import pandas as pd


def build_time_series_momentum_signals(
    prices: pd.DataFrame, lookback: int
) -> pd.DataFrame:
    """Construct time-series momentum signals from rolling returns."""
    lookback_returns = prices.pct_change(periods=lookback, fill_method=None)
    signals = pd.DataFrame(0, index=prices.index, columns=prices.columns, dtype=float)
    signals = signals.mask(lookback_returns > 0, 1.0)
    signals = signals.mask(lookback_returns < 0, -1.0)
    return signals


def directional_change_signal(price_series: pd.Series, threshold: float) -> pd.Series:
    """
    Compute event-based directional change state.

    The state is:
    1 for uptrend, -1 for downtrend, 0 before the first confirmed trend.
    """
    values = price_series.astype(float).to_numpy()
    signal = np.zeros(len(values), dtype=float)

    if len(values) == 0:
        return pd.Series(signal, index=price_series.index, name=price_series.name)

    last_high = values[0]
    last_low = values[0]
    trend = 0.0

    for i, price in enumerate(values):
        if price > last_high:
            last_high = price
        if price < last_low:
            last_low = price

        if trend >= 0 and last_high > 0 and (price / last_high) - 1.0 <= -threshold:
            trend = -1.0
            last_low = price
            last_high = price
        elif trend <= 0 and last_low > 0 and (price / last_low) - 1.0 >= threshold:
            trend = 1.0
            last_high = price
            last_low = price

        if trend == 1.0 and price > last_high:
            last_high = price
        elif trend == -1.0 and price < last_low:
            last_low = price

        signal[i] = trend

    return pd.Series(signal, index=price_series.index, name=price_series.name)


def build_dc_signals(prices: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Build directional change signals for each asset."""
    return pd.DataFrame(
        {
            column: directional_change_signal(prices[column].dropna(), threshold)
            for column in prices.columns
        }
    ).reindex(prices.index)


def build_multi_threshold_dc_signals(
    prices: pd.DataFrame, thresholds: list[float]
) -> pd.DataFrame:
    """Aggregate DC signals across thresholds via majority vote."""
    signal_stack = [build_dc_signals(prices, threshold) for threshold in thresholds]
    vote_total = sum(signal_stack)

    majority = pd.DataFrame(0, index=prices.index, columns=prices.columns, dtype=float)
    majority = majority.mask(vote_total > 0, 1.0)
    majority = majority.mask(vote_total < 0, -1.0)
    return majority
