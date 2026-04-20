from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_line_plot(
    series_map: dict[str, pd.Series],
    title: str,
    ylabel: str,
    output_path: str,
) -> str:
    """Save a labeled multi-strategy time-series chart."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for name, series in series_map.items():
        ax.plot(series.index, series, label=name, linewidth=2)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_research_outputs(
    cumulative_returns_map: dict[str, pd.Series],
    drawdowns_map: dict[str, pd.Series],
    output_dir: str = "output",
) -> dict[str, str]:
    """Save the cumulative return and drawdown charts for the research package."""
    output_root = Path(output_dir)
    return {
        "cumulative_returns": _save_line_plot(
            cumulative_returns_map,
            title="Cumulative Returns by Strategy",
            ylabel="Growth of $1",
            output_path=str(output_root / "cumulative_returns.png"),
        ),
        "drawdowns": _save_line_plot(
            drawdowns_map,
            title="Drawdowns by Strategy",
            ylabel="Drawdown",
            output_path=str(output_root / "drawdowns.png"),
        ),
    }
