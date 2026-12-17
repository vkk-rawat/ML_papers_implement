"""Extra check (not a figure of the paper): MiniDDP against PyTorch's own DistributedDataParallel.

Both run the same algorithm.  PyTorch runs it in C++, MiniDDP in Python, so MiniDDP can cost
some extra time per step.  This experiment measures how much, so that the other figures,
which are all measured with MiniDDP, can be read with that in mind.
"""
from __future__ import annotations

from pathlib import Path

import _plotstyle as ps
import presets
from miniddp.bench import measure, save_json

NAME = "official_vs_mini"
KEY = "official"
IMPLS = {"official": "PyTorch DDP", "mini": "MiniDDP"}


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    configs = [dict(model, impl=impl, warmup=s["warmup"], iters=s["iters"])
               for model in presets.get(preset, "models").values() for impl in IMPLS]
    results = measure(s["world_size"], configs, s["threads"])

    rows = []            # times are seconds per step
    for r in results:
        step = r["summary"]["iter"]
        rows.append(dict(model=r["config"]["model"], impl=r["config"]["impl"], step=step["median"], p25=step["p25"],
                         p75=step["p75"], passes=r["passes"]))
        print(f"[{KEY}] {rows[-1]['model']} {IMPLS[rows[-1]['impl']]}: {step['median']:.3f} s per step", flush=True)
    # rows come in pairs: (PyTorch DDP, MiniDDP) for each model
    extra_time = {a["model"]: b["step"] / a["step"] - 1 for a, b in zip(rows[0::2], rows[1::2])}

    data = dict(preset=preset, settings=s, rows=rows, extra_time=extra_time)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    rows = data["rows"]
    fig, ax = ps.new_figure(width=6.4, height=3.6)
    for x, row in enumerate(rows):
        slot = list(IMPLS).index(row["impl"])
        ax.bar(x, row["step"], ps.bar_width(len(rows)), color=ps.SERIES[slot], label=IMPLS[row["impl"]] if x < 2 else None)
        ax.errorbar(x, row["step"], yerr=[[row["step"] - row["p25"]], [row["p75"] - row["step"]]], color=ps.INK_2,
                    linewidth=1, capsize=3)
        ax.text(x + 0.12, row["step"], f"{row['step']:.2f} s", va="bottom", color=ps.INK_2, fontsize=8)
    ax.set_xticks(range(len(rows)), [f"{ps.MODEL_NAMES[r['model']]}\n{IMPLS[r['impl']]}" for r in rows])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("Time per step (s)")
    ax.legend()
    ps.title(ax, "The same algorithm in C++ (PyTorch DDP) and in Python (MiniDDP)",
             f"median and middle half of the steps, {data['settings']['world_size']} processes, Gloo on CPU "
             f"({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
