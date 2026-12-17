"""Fig. 6 of the paper: where the time of one training step goes, with and without overlap.

The paper splits a step into four parts: the forward pass (FWD), the backward computation
(BWD), the gradient communication (COMM) and the optimizer step (OPT).  It measures them twice:

* no overlap: all AllReduce calls start only after the backward pass has finished;
* overlap:    each bucket is sent as soon as it is full, while the backward pass is still
              running (Section 3.2.3).

With overlap, COMM is only the communication that is still running when the backward pass
ends; the rest of it is hidden inside BWD.  With Gloo on 32 GPUs the paper's step takes 26.8%
(ResNet-50) and 21.5% (BERT) less time with overlap (Section 5.1).
"""
from __future__ import annotations

from pathlib import Path

import _plotstyle as ps
import presets
from miniddp.bench import measure, save_json

NAME = "fig6_latency_breakdown"
KEY = "fig6"
PHASES = {"fwd": "FWD", "bwd_compute": "BWD", "comm_exposed": "COMM", "opt": "OPT"}


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    configs = [dict(model, overlap=overlap, warmup=s["warmup"], iters=s["iters"])
               for model in presets.get(preset, "models").values() for overlap in (False, True)]
    results = measure(s["world_size"], configs, s["threads"])

    rows = []            # one row per bar of the figure; times are medians in seconds
    for r in results:
        row = dict(model=r["config"]["model"], overlap=r["config"]["overlap"], cap=r["config"]["bucket_cap_mb"],
                   num_buckets=r["num_buckets"], megabytes=r["grad_megabytes"], step=r["summary"]["iter"]["median"],
                   passes=r["passes"])
        row.update({phase: r["summary"][phase]["median"] for phase in PHASES})
        rows.append(row)
        print(f"[{KEY}] {row['model']} overlap={row['overlap']}: {row['step']:.3f} s per step", flush=True)
    # rows come in pairs: (no overlap, overlap) for each model
    time_saved = {a["model"]: 1 - b["step"] / a["step"] for a, b in zip(rows[0::2], rows[1::2])}

    data = dict(preset=preset, settings=s, rows=rows, time_saved=time_saved)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    rows = data["rows"]
    fig, ax = ps.new_figure(width=6.4, height=3.8)
    for x, row in enumerate(rows):
        base = rows[x - x % 2]                               # the "no overlap" bar of the same model
        # A bar is as tall as the median step.  It is split in proportion to the median of each part.
        scale = row["step"] / base["step"] / sum(row[phase] for phase in PHASES)
        bottom = 0.0
        for slot, (phase, label) in enumerate(PHASES.items()):
            height = row[phase] * scale
            ax.bar(x, height, ps.bar_width(len(rows)), bottom=bottom, color=ps.SERIES[slot], edgecolor=ps.SURFACE,
                   linewidth=1.5, label=label if x == 0 else None)
            bottom += height
        ax.text(x, bottom + 0.02, f"{bottom:.2f}", ha="center", color=ps.INK_2, fontsize=8)
    ax.set_xticks(range(len(rows)), [f"{ps.MODEL_NAMES[r['model']]}\n{'overlap' if r['overlap'] else 'no overlap'}"
                                     for r in rows])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Time per step (no overlap = 1)")
    ax.legend(ncols=4, loc="upper right")
    ps.title(ax, "Where the time of one training step goes",
             f"{data['settings']['world_size']} processes, Gloo on CPU, {rows[0]['cap']:g} MB buckets "
             f"({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
