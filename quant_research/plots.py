from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def _save_line_plot(
    series_map: dict[str, pd.Series],
    title: str,
    ylabel: str,
    output_path: str,
    y_as_percent: bool = False,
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
    if y_as_percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_bar_chart(
    table: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    ylabel: str,
    output_path: str,
    y_as_percent: bool = False,
) -> str:
    """Save a report-ready comparison bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(table[x_column], table[y_column], color="#4C72B0")
    ax.set_title(title)
    ax.set_xlabel(x_column)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=15)
    if y_as_percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _save_cost_sensitivity_plot(
    sensitivity_table: pd.DataFrame, output_path: str
) -> str:
    """Save a line chart showing performance under different cost assumptions."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for strategy, data in sensitivity_table.groupby("Strategy"):
        strategy_data = data.sort_values("Transaction Cost Rate")
        ax.plot(
            strategy_data["Transaction Cost Rate"] * 10000,
            strategy_data["Total Return"],
            marker="o",
            linewidth=2,
            label=strategy,
        )

    ax.set_title("Transaction Cost Sensitivity")
    ax.set_xlabel("Transaction Cost (bps)")
    ax.set_ylabel("Total Return")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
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
    turnover_summary: pd.DataFrame,
    cost_sensitivity: pd.DataFrame,
    output_dir: str = "outputs",
) -> dict[str, str]:
    """Save the cumulative return and drawdown charts for the research package."""
    output_root = Path(output_dir)
    plot_paths = {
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
            y_as_percent=True,
        ),
        "turnover_comparison": _save_bar_chart(
            turnover_summary,
            x_column="Strategy",
            y_column="Turnover",
            title="Turnover by Strategy",
            ylabel="Turnover",
            output_path=str(output_root / "turnover_comparison.png"),
            y_as_percent=True,
        ),
        "trade_count_comparison": _save_bar_chart(
            turnover_summary,
            x_column="Strategy",
            y_column="Number of Trades",
            title="Trade Count by Strategy",
            ylabel="Number of Trades",
            output_path=str(output_root / "trade_count_comparison.png"),
        ),
        "cost_sensitivity_plot": _save_cost_sensitivity_plot(
            cost_sensitivity,
            output_path=str(output_root / "cost_sensitivity.png"),
        ),
    }
    return plot_paths
