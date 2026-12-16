"""Figures for the toy experiment: the training curve and the attention maps.

Style: one hue (blue) for the data, text in grey, a light grid, one y-axis per chart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
# One hue from light to dark: the right scale for "how much" (an attention weight from 0 to 1).
BLUES = LinearSegmentedColormap.from_list("blues", [SURFACE, "#84b9f3", BLUE, "#0e3d7e"])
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
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK_2,
    })


def plot_training(history: dict, floor: float, path: Path, task: str, window: int = 25) -> Path:
    """Loss per step (with a running average) and, below it, the learning-rate schedule."""
    _style()
    steps, loss, lr = history["step"], history["loss"], history["lr"]
    average = [sum(loss[max(0, i + 1 - window): i + 1]) / min(i + 1, window) for i in range(len(loss))]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True, height_ratios=[2, 1])

    top.plot(steps, loss, color=BLUE, linewidth=0.8, alpha=0.3, label="each step")
    top.plot(steps, average, color=BLUE, linewidth=2, label=f"average of the last {window} steps")
    top.axhline(floor, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
    # The loss can never be below this line, so a label under it never covers the curve.
    top.annotate(f"lowest loss label smoothing allows ({floor:.2f})", (1.0, floor),
                 xycoords=("axes fraction", "data"), xytext=(-2, -4), textcoords="offset points",
                 ha="right", va="top", color=INK_2, fontsize=8)
    top.set_ylim(bottom=0)
    top.set_ylabel("training loss")
    top.set_title(f"Training loss on the '{task}' task")
    top.legend(loc="upper right")

    bottom.plot(steps, lr, color=BLUE, linewidth=2)
    bottom.set_ylim(bottom=0)
    bottom.set_ylabel("learning rate")
    bottom.set_xlabel("training step")
    bottom.set_title("Learning rate: linear warm-up, then 1 / sqrt(step)  (Equation 3)")

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_attention(attention, src_tokens: list, out_tokens: list, path: Path, task: str) -> Path:
    """Encoder-decoder attention as heat maps: one panel per (decoder layer, head).

    attention: [layers, heads, T, S].  Row = the output token being written,
    column = the input token it looks at.  Every row sums to 1.
    """
    _style()
    layers, heads = attention.shape[0], attention.shape[1]
    fig, axes = plt.subplots(layers, heads, figsize=(2.35 * heads + 1.0, 2.5 * layers + 0.9), squeeze=False)
    for layer in range(layers):
        for head in range(heads):
            ax = axes[layer][head]
            image = ax.imshow(attention[layer, head].numpy(), cmap=BLUES, vmin=0, vmax=1, aspect="equal")
            ax.set_title(f"layer {layer + 1}, head {head + 1}", fontsize=9)
            ax.set_xticks(range(len(src_tokens)), src_tokens if layer == layers - 1 else [], fontsize=7.5)
            ax.set_yticks(range(len(out_tokens)), out_tokens if head == 0 else [], fontsize=7.5)
            # thin white lines between the cells
            ax.set_xticks([x - 0.5 for x in range(1, len(src_tokens))], minor=True)
            ax.set_yticks([y - 0.5 for y in range(1, len(out_tokens))], minor=True)
            ax.grid(False)
            ax.grid(which="minor", color=SURFACE, linewidth=1.2)
            ax.tick_params(which="minor", length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(True)
            if layer == layers - 1:
                ax.set_xlabel("input token")
            if head == 0:
                ax.set_ylabel("output token being written")
    fig.suptitle(f"Where the decoder looks in the input while it writes each output token  (task: {task})",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 0.93, 0.96))
    bar = fig.colorbar(image, cax=fig.add_axes((0.945, 0.2, 0.012, 0.6)))
    bar.set_label("attention weight", color=INK_2)
    bar.outline.set_edgecolor(AXIS)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
