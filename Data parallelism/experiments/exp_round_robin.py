"""Fig. 12 of the paper: sending the buckets through several process groups in turn.

One process group runs its AllReduce calls one after another.  With k groups used in
round-robin order, up to k buckets can travel at the same time (Sections 3.3 and 5.4).
The paper compares 1, 3 and 5 groups (rr1, rr3, rr5) on up to 32 GPUs.  With Gloo, rr3 is
consistently faster than rr1 for ResNet-50; with NCCL there is almost no difference for
ResNet-50, and rr3 is 33% faster than rr1 for BERT on 16 GPUs.
"""
from __future__ import annotations

from pathlib import Path

import _plotstyle as ps
import presets
from miniddp.bench import measure, save_json

NAME = "fig12_round_robin"
KEY = "fig12"


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    models = presets.get(preset, "models")
    rows = []
    for world_size in sorted(set(s["resnet_world_sizes"] + s["bert_world_sizes"])):
        names = [name for name in models if world_size in s[f"{name}_world_sizes"]]
        configs = [dict(models[name], round_robin=k, warmup=s["warmup"], iters=s["iters"])
                   for name in names for k in s["round_robin"]]
        for r in measure(world_size, configs, s["threads"]):
            rows.append(dict(world_size=world_size, model=r["config"]["model"], groups=r["config"]["round_robin"],
                             median=r["summary"]["iter"]["median"], passes=r["passes"]))
            print(f"[{KEY}] {world_size} processes, {rows[-1]['model']}, {rows[-1]['groups']} process group(s): "
                  f"{rows[-1]['median']:.3f} s per step", flush=True)
    data = dict(preset=preset, settings=s, rows=rows)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s, rows = data["settings"], data["rows"]
    model_names = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = ps.new_figure(1, len(model_names), width=4.2 * len(model_names), height=3.6, squeeze=False)
    for ax, model in zip(axes[0], model_names):
        world_sizes = sorted({r["world_size"] for r in rows if r["model"] == model})
        for slot, world_size in enumerate(world_sizes):
            points = [r for r in rows if r["model"] == model and r["world_size"] == world_size]
            ps.line(ax, range(len(points)), [r["median"] for r in points], slot, label=f"{world_size} processes")
        ax.set_xticks(range(len(s["round_robin"])), s["round_robin"])
        ps.start_at_zero(ax)
        ax.set_xlabel("Number of process groups used in turn")
        ax.set_ylabel("Median time per step (s)")
        if len(world_sizes) > 1:
            ax.legend(loc="lower left")                     # the lines are far above zero: this corner is empty
        ps.title(ax, ps.MODEL_NAMES[model],
                 f"{', '.join(map(str, world_sizes))} processes, Gloo on CPU ({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
