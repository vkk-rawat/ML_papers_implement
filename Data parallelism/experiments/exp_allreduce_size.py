"""Fig. 2(a,b) of the paper: many small AllReduce calls are slower than a few large ones.

The paper sums 60M float32 values across processes with AllReduce, cut into pieces of 1K,
10K, ... 10M values.  All calls are launched at once and then waited for, the way DDP sends
its buckets.  The total time drops as the pieces get bigger; with Gloo it stops dropping at
about 500K values per call (Section 3.2.2).  This is the reason for gradient bucketing.
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from matplotlib.ticker import FormatStrFormatter, LogLocator

import _plotstyle as ps
import presets
from miniddp import run_distributed
from miniddp.bench import save_json

NAME = "fig2ab_allreduce_size"
KEY = "fig2ab"


def allreduce_worker(rank: int, world_size: int, total_params: int, chunk_params: list, reps: int) -> list:
    """For each chunk size, time the AllReduce of ``total_params`` values, ``reps`` times."""
    seconds = []
    for chunk in chunk_params:
        tensors = [torch.ones(min(chunk, total_params - start)) for start in range(0, total_params, chunk)]
        samples = []
        for _ in range(reps + 1):
            dist.barrier()                                                  # all processes start together
            t0 = time.perf_counter()
            works = [dist.all_reduce(t, async_op=True) for t in tensors]    # launch every call ...
            for work in works:
                work.wait()                                                 # ... then wait for all of them
            samples.append(time.perf_counter() - t0)
        seconds.append(samples[1:])                                         # the first repetition is a warm-up
    return seconds


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    results = []
    for world_size in s["world_sizes"]:
        seconds = run_distributed(allreduce_worker, world_size, s["total_params"], s["chunk_params"], s["reps"],
                                  timeout_s=300)[0]                         # rank 0's times
        median = [statistics.median(samples) for samples in seconds]
        results.append(dict(world_size=world_size, seconds=seconds, median=median))
        for chunk, m in zip(s["chunk_params"], median):
            calls = -(-s["total_params"] // chunk)
            print(f"[{KEY}] {world_size} processes, {chunk:>10,} values per call ({calls:>6,} calls): {m:.3f} s",
                  flush=True)
    data = dict(preset=preset, settings=s, results=results)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s = data["settings"]
    chunks = s["chunk_params"]
    fig, ax = ps.new_figure(width=6.4, height=3.8)
    for slot, res in enumerate(data["results"]):
        ps.line(ax, chunks, res["median"], slot, label=f"{res['world_size']} processes")
        ax.fill_between(chunks, [min(x) for x in res["seconds"]], [max(x) for x in res["seconds"]],
                        color=ps.SERIES[slot], alpha=0.15, linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(chunks, [f"{c // 1000}K" if c < 1_000_000 else f"{c // 1_000_000}M" for c in chunks])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(LogLocator(subs=[1, 2, 5]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))                  # 0.1, not 10^-1
    ax.set_xlabel("Values per AllReduce call")
    ax.set_ylabel("Total time (s)")
    if len(data["results"]) > 1:
        ax.legend()
    ps.title(ax, f"Time to AllReduce {s['total_params'] / 1e6:.0f}M float32 values, by the size of one call",
             f"median and range of {s['reps']} runs, Gloo on CPU ({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
