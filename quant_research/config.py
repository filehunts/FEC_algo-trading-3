from __future__ import annotations

from dataclasses import dataclass, field


UNIVERSE = ["SPY", "QQQ", "TLT", "GLD"]
START_DATE = "2010-01-01"
END_DATE = None
MOMENTUM_LOOKBACK = 252
DC_THRESHOLD = 0.02
DC_MULTI_THRESHOLDS = [0.01, 0.02, 0.03]
TRADING_DAYS = 252


@dataclass(frozen=True)
class ResearchConfig:
    """Configuration inputs for the research pipeline."""

    universe: list[str] = field(default_factory=lambda: UNIVERSE.copy())
    start_date: str = START_DATE
    end_date: str | None = END_DATE
    momentum_lookback: int = MOMENTUM_LOOKBACK
    dc_threshold: float = DC_THRESHOLD
    dc_multi_thresholds: list[float] = field(
        default_factory=lambda: DC_MULTI_THRESHOLDS.copy()
    )
    trading_days: int = TRADING_DAYS

    def __post_init__(self) -> None:
        if not self.universe:
            raise ValueError("universe must contain at least one ticker.")
        if self.momentum_lookback <= 0:
            raise ValueError("momentum_lookback must be positive.")
        if self.trading_days <= 0:
            raise ValueError("trading_days must be positive.")
        if self.dc_threshold <= 0:
            raise ValueError("dc_threshold must be positive.")
        if not self.dc_multi_thresholds:
            raise ValueError("dc_multi_thresholds must contain at least one threshold.")
        if any(value <= 0 for value in self.dc_multi_thresholds):
            raise ValueError("dc_multi_thresholds values must all be positive.")
