"""Figures for the comparison: the error of every row, and the accuracy when the rows are unequal in size.

Style: one colour per scheme (the same in both figures), text in grey, a light grid, one y-axis per chart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"one scale": "#257de0", "one scale per row": "#f47230"}       # blue and orange
DPI = 150


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.minor.size": 0, "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK_2,
    })


def _titles(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, pad=22)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=INK_2, fontsize=8.5, va="bottom")


def plot_rows(row_range, row_error: dict, path: Path) -> Path:
    """One dot per row of the weight matrix: how large the row is, and its error after INT8."""
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    smallest = min(range(len(row_range)), key=lambda i: row_range[i])
    for name, errors in row_error.items():
        ax.scatter(row_range, errors, s=30, color=COLORS[name], edgecolor=SURFACE, linewidth=0.9, zorder=3,
                   label=name)
        # name each cloud next to its left end (the smallest row), in the text colour
        ax.annotate(name, (row_range[smallest], errors[smallest]), xytext=(16, 0), textcoords="offset points",
                    va="center", fontsize=8.5)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("size of the row: its largest weight minus its smallest")
    ax.set_ylabel("weight error of the row")
    ax.legend(loc="upper right")
    _titles(ax, "With one scale, the smaller a row is, the larger its error",
            f"Each dot is one of the {len(row_range)} rows of the layer's weight matrix, stored as INT8.")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_unequal_rows(unequal: list, float_accuracy: float, path: Path) -> Path:
    """Test accuracy after INT8 against how unequal the rows are.  Each dot is one network."""
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ratio = [entry["largest_row_over_smallest"] for entry in unequal]
    lowest = 1.0
    for name, color in COLORS.items():
        accuracy = [entry[name]["accuracy"] for entry in unequal]
        lowest = min(lowest, *accuracy)
        ax.plot(ratio, accuracy, color=color, linewidth=2, marker="o", markersize=6.5, markeredgecolor=SURFACE,
                markeredgewidth=1.2, zorder=3)
        ax.annotate(f"{name}: {accuracy[-1]:.1%}", (ratio[-1], accuracy[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=8.5)        # the name at the line's end
    ax.set_xscale("log")
    ax.set_xlim(ratio[0] / 1.6, ratio[-1] * 60)                    # room on the right for the names
    ax.set_xticks([10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}×"))
    ax.minorticks_off()
    ax.set_ylim(int(lowest * 20) / 20, 1.0)                        # down to the next 5% below the lowest dot
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("size of the largest row ÷ size of the smallest row (rows in use)")
    ax.set_ylabel("test accuracy after INT8")
    _titles(ax, "When the rows differ a lot in size, one scale breaks",
            f"Each dot is a network that computes the same as the trained one ({float_accuracy:.2%} before INT8).")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
