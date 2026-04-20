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
    values = price_series.astype(float)
    signal = pd.Series(0.0, index=price_series.index, name=price_series.name)

    if values.empty:
        return signal

    last_high = np.nan
    last_low = np.nan
    trend = 0.0

    for timestamp, price in values.items():
        if pd.isna(price):
            signal.loc[timestamp] = 0.0
            continue

        if np.isnan(last_high) or np.isnan(last_low):
            last_high = price
            last_low = price
            signal.loc[timestamp] = trend
            continue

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

        signal.loc[timestamp] = trend

    return signal


def persist_directional_positions(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Carry the latest non-zero DC trend forward until a new reversal is detected.
    """
    return signals.replace(0.0, np.nan).ffill().fillna(0.0)


def build_dc_signals(prices: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Build directional change signals for each asset."""
    signals = pd.DataFrame(
        {
            column: directional_change_signal(prices[column], threshold)
            for column in prices.columns
        },
        index=prices.index,
    )
    return persist_directional_positions(signals)


def build_multi_threshold_dc_signals(
    prices: pd.DataFrame, threshold_weights: dict[float, float]
) -> pd.DataFrame:
    """Aggregate DC signals across thresholds via configurable weighted voting."""
    weighted_vote = pd.DataFrame(
        0.0, index=prices.index, columns=prices.columns, dtype=float
    )

    for threshold, weight in threshold_weights.items():
        weighted_vote = weighted_vote.add(
            build_dc_signals(prices, threshold) * weight, fill_value=0.0
        )

    signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns, dtype=float)
    signals = signals.mask(weighted_vote > 0, 1.0)
    signals = signals.mask(weighted_vote < 0, -1.0)
    return persist_directional_positions(signals)
