"""Shared matplotlib style for every figure (static PNGs on a light surface).

Follows the dataviz method:
* the validated reference palette in its fixed categorical order (never cycled);
* text in ink colours, never in series colours;
* thin marks: 2 px lines and markers with a 2 px surface ring;
* solid hairline grid and recessive axes;
* a legend for >= 2 series, plus sparing direct labels;
* one y-axis per chart (never dual axes);
* reference lines dashed, in secondary ink, ending in their name.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Categorical slots, light mode, fixed order: blue, orange, aqua, yellow, magenta, green, violet, red.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Sequential blue ramp (light -> dark) for ordered categories (e.g. sync_every 1/2/4/8).
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
DPI = 150
#: How the benchmark models are called in the figures.
MODEL_NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "resnet152": "ResNet-152", "bert": "BERT-like"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": INK_2,
    })


def new_figure(nrows: int = 1, ncols: int = 1, width: float = 6.4, height: float = 3.6, **kw):
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    return fig, axes


def title(ax, text: str, subtitle: Optional[str] = None) -> None:
    """Title in primary ink; an optional subtitle (secondary ink) beneath it."""
    if subtitle:
        ax.set_title(text, pad=18)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=8, va="bottom", ha="left")
    else:
        ax.set_title(text)


def line(ax, x, y, slot: int = 0, label: Optional[str] = None, color: Optional[str] = None, marker: str = "o",
         **kw):
    """A 2 px series line with ringed markers (surface-coloured edge = the 2 px ring)."""
    c = color or SERIES[slot]
    return ax.plot(x, y, color=c, label=label, marker=marker, markersize=6, markeredgecolor=SURFACE,
                   markeredgewidth=1.5, **kw)[0]


def start_at_zero(ax) -> None:
    """Start the y-axis at zero and keep some room above the highest mark."""
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)


def end_label(ax, x, y, text: str, dx: float = 6, dy: float = 0) -> None:
    """Direct label at a line's end, in secondary ink (identity comes from the mark beside it)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK_2, fontsize=8, va="center")


def reference_line(ax, y: Optional[float] = None, x: Optional[float] = None, label: str = "") -> None:
    """Dashed 1.5 px reference line in secondary ink, ending in its name."""
    if y is not None:
        ax.axhline(y, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
        if label:
            ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", va="bottom", color=INK_2, fontsize=7.5)
    if x is not None:
        ax.axvline(x, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
        if label:
            ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", ha="left", va="top", color=INK_2, fontsize=7.5)


def boxplot(ax, data: Sequence[Sequence[float]], positions: Sequence[float], color: str = SERIES[0],
            width: float = 0.5) -> None:
    """Thin box-and-whisker plot (the paper's Figs. 7-9 use box plots)."""
    bp = ax.boxplot(list(data), positions=list(positions), widths=width, patch_artist=True, showfliers=True,
                    medianprops=dict(color=INK, linewidth=1.5),
                    boxprops=dict(facecolor=color + "33", edgecolor=color, linewidth=1.2),
                    whiskerprops=dict(color=color, linewidth=1.0),
                    capprops=dict(color=color, linewidth=1.0),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=INK_2, markeredgecolor="none",
                                    alpha=0.6))
    return bp


def bar_width(n_slots: int, fig_width_in: float = 6.4, max_px: float = 24) -> float:
    """Bar width in slot units so a bar is at most ``max_px`` pixels thick (thin marks)."""
    slot_px = fig_width_in * DPI * 0.8 / max(n_slots, 1)
    return min(0.6, max_px / slot_px)


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path
