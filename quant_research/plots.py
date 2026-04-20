from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_strategy_comparison(
    cumulative_returns_map: dict[str, pd.Series],
    drawdowns_map: dict[str, pd.Series],
    output_path: str | None = "output/strategy_comparison.png",
) -> str | None:
    """Plot cumulative returns and drawdowns for all strategies."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    for name, series in cumulative_returns_map.items():
        axes[0].plot(series.index, series, label=name, linewidth=2)
    axes[0].set_title("Cumulative Returns")
    axes[0].set_ylabel("Growth of $1")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for name, series in drawdowns_map.items():
        axes[1].plot(series.index, series, label=name, linewidth=2)
    axes[1].set_title("Drawdowns")
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return output_path
