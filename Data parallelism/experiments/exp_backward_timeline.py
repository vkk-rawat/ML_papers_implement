"""Fig. 2(c,d) of the paper: gradients become ready one after another during the backward pass.

The paper runs the backward pass of ResNet-152 (about 60M parameters) and records when the
gradient of each parameter is ready.  The gradients do not all arrive at the end.  They
arrive layer by layer, from the last layer to the first, so DDP can start sending the first
buckets long before the backward pass is over (Section 3.2.2).

DDP fills its buckets in the reverse order of ``model.parameters()`` and assumes that this
is close to the order in which the gradients become ready (Section 3.2.3).  This experiment
also checks that assumption with one number, Kendall's tau (1.0 = exactly that order).
"""
from __future__ import annotations

import functools
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau

import _plotstyle as ps
import presets
from miniddp import run_distributed
from miniddp.bench import save_json
from miniddp.models import build_benchmark_model

NAME = "fig2cd_backward_timeline"
KEY = "fig2cd"


def timeline_worker(rank: int, world_size: int, s: dict) -> dict:
    """Run the backward pass ``runs`` times and record when each gradient is ready."""
    torch.manual_seed(0)
    model, make_batch = build_benchmark_model(s["model"], image_size=s["image_size"])
    x, y = make_batch(s["batch_size"], torch.Generator().manual_seed(0))
    params = list(model.parameters())
    ready = [0.0] * len(params)

    def hook(index, param):                       # autograd calls this when param.grad is ready
        ready[index] = time.perf_counter()

    for index, p in enumerate(params):
        p.register_post_accumulate_grad_hook(functools.partial(hook, index))
    runs = []
    for _ in range(s["runs"] + 1):
        loss = F.cross_entropy(model(x), y)
        t0 = time.perf_counter()
        loss.backward()
        runs.append([t - t0 for t in ready])      # seconds since the backward pass started
        model.zero_grad()
    return dict(numel=[p.numel() for p in params], ready=runs[1:])      # the first run is a warm-up


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    out = run_distributed(timeline_worker, 1, s, threads=s["threads"], timeout_s=300)[0]
    ready = np.array(out["ready"])                                      # [run, parameter]
    median = np.median(ready, axis=0)
    order = np.argsort(median)                                          # parameters in ready order
    values_ready = np.cumsum(np.array(out["numel"])[order])             # how many values have a gradient by then
    half = median[order][np.searchsorted(values_ready, values_ready[-1] / 2)]
    # Do the gradients become ready in the reverse order of model.parameters()?
    tau = kendalltau(median, np.arange(len(median))[::-1])[0]
    data = dict(preset=preset, settings=s, num_tensors=len(median), num_values=int(values_ready[-1]),
                values_ready=values_ready, seconds=median[order], seconds_min=ready.min(axis=0)[order],
                seconds_max=ready.max(axis=0)[order],
                backward_seconds=median.max(), first_ready_seconds=median.min(), half_ready_seconds=half, tau=tau)
    data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    print(f"[{KEY}] {s['model']}: backward {data['backward_seconds']:.2f} s, first gradient after "
          f"{data['first_ready_seconds']:.3f} s, half of the values after {half:.2f} s, tau {tau:.3f}", flush=True)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s = data["settings"]
    millions = [v / 1e6 for v in data["values_ready"]]
    fig, ax = ps.new_figure(width=6.4, height=3.8)
    ax.fill_between(millions, data["seconds_min"], data["seconds_max"], color=ps.SERIES[0], alpha=0.2, linewidth=0)
    ax.plot(millions, data["seconds"], color=ps.SERIES[0])
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Parameter values whose gradient is ready (millions)")
    ax.set_ylabel("Time since backward started (s)")
    ps.title(ax, "When the gradients become ready during the backward pass",
             f"{ps.MODEL_NAMES[s['model']]}, batch of {s['batch_size']} images of {s['image_size']}x{s['image_size']}, "
             f"CPU; median and range of {s['runs']} runs ({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
