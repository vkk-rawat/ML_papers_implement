"""Figs. 7 and 8 of the paper: time per step for different bucket sizes.

``bucket_cap_mb`` decides how many gradients travel in one AllReduce call.  With 0 MB every
gradient is sent on its own: many small calls.  With a very large bucket the whole model is
one call, and nothing can be sent before the backward pass ends.  The paper finds the best
size in between (Section 5.2).  With Gloo on 16 GPUs it is 5 MB for both ResNet-50 and BERT;
PyTorch's default is 25 MB.  Fig. 7 uses 16 GPUs and Fig. 8 uses 32.
"""
from __future__ import annotations

from pathlib import Path

import _plotstyle as ps
import presets
from miniddp.bench import measure, save_json

NAME = "fig7_8_bucket_size"
KEY = "fig7_8"


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    models = presets.get(preset, "models")
    configs = [dict(models[name], bucket_cap_mb=cap, warmup=s["warmup"], iters=s["iters"])
               for name in models for cap in s[f"{name}_caps"]]
    rows = []
    for world_size in s["world_sizes"]:
        for r in measure(world_size, configs, s["threads"]):
            rows.append(dict(world_size=world_size, model=r["config"]["model"], cap=r["config"]["bucket_cap_mb"],
                             num_buckets=r["num_buckets"], median=r["summary"]["iter"]["median"], passes=r["passes"],
                             steps=r["phases"]["iter"]))                    # every timed step, for the box plot
            print(f"[{KEY}] {world_size} processes, {rows[-1]['model']}, {rows[-1]['cap']:g} MB "
                  f"({rows[-1]['num_buckets']} buckets): {rows[-1]['median']:.3f} s per step", flush=True)
    data = dict(preset=preset, settings=s, rows=rows)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s = data["settings"]
    model_names = list(dict.fromkeys(r["model"] for r in data["rows"]))
    paths = []
    for world_size in s["world_sizes"]:
        fig, axes = ps.new_figure(1, len(model_names), width=4.2 * len(model_names), height=3.8, squeeze=False)
        for slot, (ax, model) in enumerate(zip(axes[0], model_names)):
            rows = [r for r in data["rows"] if r["world_size"] == world_size and r["model"] == model]
            ps.boxplot(ax, [r["steps"] for r in rows], range(len(rows)), color=ps.SERIES[slot])
            ax.set_xticks(range(len(rows)), [f"{r['cap']:g}\n{r['num_buckets']}" for r in rows])
            ax.set_xlabel("Bucket size (MB), and the number of buckets it gives")
            ax.set_ylabel("Time per step (s)")
            ps.title(ax, ps.MODEL_NAMES[model], f"{world_size} processes, {len(rows[0]['steps'])} steps per box")
        fig.suptitle(f"Time per step for different bucket sizes ({data['preset']} preset, Gloo on CPU)",
                     x=0.01, ha="left", fontsize=10, fontweight="semibold", color=ps.INK)
        paths.append(ps.save(fig, Path(out_dir) / f"{NAME}_{world_size}procs.png"))
    return paths
