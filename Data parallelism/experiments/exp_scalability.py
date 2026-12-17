"""Figs. 9 and 10 of the paper: more processes, and skipping synchronization.

Fig. 9: the time per step grows when more processes take part, because the gradients have
to travel between more of them (Section 5.3).  With Gloo on 256 GPUs a step takes about 3
times as long as on one GPU for ResNet-50, and about 6 times as long for BERT.

Fig. 10: with ``no_sync`` the gradients are synchronized only every n-th step, so the
average time per step drops.  The paper measures n = 1, 2, 4 and 8 with ResNet-50.

Every process gets one thread here, the way every process has its own GPU in the paper: one
more process brings its own compute.  But the processes still share one processor, which
slows each of them down a little.  To tell that apart from the cost of synchronizing, the
same processes are also timed while they train side by side without talking to each other.
"""
from __future__ import annotations

from pathlib import Path

import _plotstyle as ps
import presets
from miniddp.bench import measure, save_json

NAME = "fig9_10_scalability"
KEY = "fig9_10"
ALONE = dict(color=ps.INK_2, linestyle=(0, (6, 4)), linewidth=1.2, marker="o", markersize=4)


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    models = presets.get(preset, "models")
    rows = []
    for world_size in sorted(set(s["resnet_world_sizes"] + s["bert_world_sizes"])):
        configs = []
        if world_size in s["resnet_world_sizes"]:
            configs += [dict(models["resnet"], sync_every=n) for n in s["sync_every"]]
            configs += [dict(models["resnet"], impl="local")]           # no MiniDDP: nothing is synchronized
        if world_size in s["bert_world_sizes"]:
            configs += [dict(models["bert"]), dict(models["bert"], impl="local")]
        configs = [dict(c, warmup=s["warmup"], iters=s["iters"]) for c in configs]
        for r in measure(world_size, configs, s["threads"]):
            step, c = r["summary"]["iter"], r["config"]
            rows.append(dict(world_size=world_size, model=c["model"], impl=c["impl"], sync_every=c["sync_every"],
                             median=step["median"], mean=step["mean"], passes=r["passes"]))
            what = "no synchronization" if c["impl"] == "local" else f"sync every {c['sync_every']}"
            print(f"[{KEY}] {world_size} processes, {c['model']}, {what}: "
                  f"median {step['median']:.3f} s, mean {step['mean']:.3f} s per step", flush=True)
    data = dict(preset=preset, settings=s, rows=rows)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s, rows = data["settings"], data["rows"]
    model_names = list(dict.fromkeys(r["model"] for r in rows))
    setup = f"one thread per process, Gloo on CPU ({data['preset']} preset)"

    def points(model, impl, sync_every=1):
        chosen = [r for r in rows if (r["model"], r["impl"], r["sync_every"]) == (model, impl, sync_every)]
        return [r["world_size"] for r in chosen], chosen

    # Fig. 9: time per step against the number of processes, synchronizing every step
    fig, axes = ps.new_figure(1, len(model_names), width=4.2 * len(model_names), height=3.6, squeeze=False)
    for ax, model in zip(axes[0], model_names):
        x, chosen = points(model, "mini")
        ps.line(ax, x, [r["median"] for r in chosen], label="MiniDDP, synchronize every step")
        x, chosen = points(model, "local")
        ax.plot(x, [r["median"] for r in chosen], label="no synchronization", **ALONE)
        ax.set_xticks(x)
        ps.start_at_zero(ax)
        ax.set_xlabel("Number of processes")
        ax.set_ylabel("Median time per step (s)")
        ax.legend(loc="upper left")                         # the times grow to the right: this corner is empty
        ps.title(ax, ps.MODEL_NAMES[model], setup)
    fig9 = ps.save(fig, Path(out_dir) / "fig9_scalability.png")

    # Fig. 10: average time per step when the gradients are synchronized only every n-th step
    fig, ax = ps.new_figure(width=6.4, height=3.6)
    intervals = s["sync_every"]
    for i, n in enumerate(intervals):
        x, chosen = points(model_names[0], "mini", n)
        color = ps.BLUE_RAMP[round(i * 5 / max(1, len(intervals) - 1))]
        ps.line(ax, x, [r["mean"] for r in chosen], color=color,
                label="synchronize every step" if n == 1 else f"every {n} steps")
    x, chosen = points(model_names[0], "local")
    ax.plot(x, [r["mean"] for r in chosen], label="no synchronization", **ALONE)
    ax.set_xticks(x)
    ps.start_at_zero(ax)
    ax.set_xlabel("Number of processes")
    ax.set_ylabel("Average time per step (s)")
    ax.legend(loc="upper left")                             # the times grow to the right: this corner is empty
    ps.title(ax, f"{ps.MODEL_NAMES[model_names[0]]}: skipping gradient synchronization", setup)
    fig10 = ps.save(fig, Path(out_dir) / "fig10_no_sync.png")
    return [fig9, fig10]
