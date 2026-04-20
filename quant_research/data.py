from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_adjusted_close(
    tickers: list[str], start_date: str, end_date: str | None = None
) -> pd.DataFrame:
    """Download adjusted close prices for a list of assets."""
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if data.empty:
        raise ValueError("No data was downloaded. Check tickers or date range.")

    if "Close" in data.columns:
        prices = data["Close"].copy()
    else:
        prices = data.copy()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.reindex(columns=tickers)
    prices = prices.dropna(axis=1, how="all").sort_index()

    if prices.empty:
        raise ValueError("Downloaded price table is empty after cleaning.")

    return prices.ffill().dropna(how="any")


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns from price data."""
    return prices.pct_change(fill_method=None).fillna(0.0)
