"""Fig. 11 of the paper: does skipping synchronization slow down learning?

With ``no_sync`` the processes synchronize their gradients only every n-th iteration.  The
gradients of those n iterations add up, and the optimizer steps once per synchronization.
The paper trains a ResNet on MNIST with n = 1, 2, 4 and 8 (Section 5.3):

* batch size 8, learning rate 0.02: skipping makes almost no difference to the loss;
* batch size 256, learning rate 0.06: skipping hurts the final loss.  More gradients add up
  between two optimizer steps, "which implicitly requires using a smaller learning rate".

As in the paper, the dots are the measured losses and the lines are the same losses smoothed
with an order 3 low-pass filter (``filtfilt``).  The paper does not give the filter's cutoff;
0.05 is used here.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt

import _plotstyle as ps
import presets
from miniddp import MiniDDP, run_distributed
from miniddp.bench import save_json
from miniddp.data import load_mnist
from miniddp.models import MnistResNet

NAME = "fig11_convergence"
KEY = "fig11"


def convergence_worker(rank: int, world_size: int, s: dict, batch_size: int, lr: float) -> list:
    """Train once for every n in ``sync_every``; return this process's loss at every iteration."""
    x, y = load_mnist(train=True)
    x, y = x[rank::world_size], y[rank::world_size]         # every process trains on its own part of MNIST
    curves = []
    for n in s["sync_every"]:
        torch.manual_seed(0)                                # the same start and the same batches for every n
        model = MiniDDP(MnistResNet(widths=tuple(s["mnist_widths"])))
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        curve = []
        for it in range(s["iterations"]):
            idx = torch.randint(len(x), (batch_size,))
            sync = (it + 1) % n == 0
            with nullcontext() if sync else model.no_sync():
                loss = F.cross_entropy(model(x[idx]), y[idx])
                loss.backward()                             # without sync the gradient just adds up in .grad
            if sync:
                opt.step()
                opt.zero_grad()
            curve.append(loss.item())
        curves.append(curve)
    return curves


def run(preset: str, out_dir: Path) -> dict:
    s = presets.get(preset, KEY)
    runs = []
    for batch_size, lr in s["settings"]:
        per_rank = run_distributed(convergence_worker, s["world_size"], s, batch_size, lr, threads=s["threads"],
                                   timeout_s=300)
        for n, loss in zip(s["sync_every"], np.mean(per_rank, axis=0)):     # the mean loss over the processes
            final = float(loss[-len(loss) // 5:].mean())                    # over the last fifth of the run
            runs.append(dict(batch_size=batch_size, lr=lr, sync_every=n, final_loss=final, loss=loss.tolist()))
            print(f"[{KEY}] batch {batch_size}, lr {lr}, sync every {n}: final loss {final:.3f}", flush=True)
    data = dict(preset=preset, settings=s, runs=runs)
    save_json(Path(out_dir) / f"{NAME}.json", data)
    return data


def plot(data: dict, out_dir: Path) -> list:
    s = data["settings"]
    b, a = butter(3, 0.05)                                  # order 3 low-pass filter
    fig, axes = ps.new_figure(1, len(s["settings"]), width=4.4 * len(s["settings"]), height=3.8, squeeze=False)
    for ax, (batch_size, lr) in zip(axes[0], s["settings"]):
        runs = [r for r in data["runs"] if r["batch_size"] == batch_size]
        for i, r in enumerate(runs):
            color = ps.BLUE_RAMP[round(i * 5 / max(1, len(runs) - 1))]
            ax.plot(r["loss"], ".", color=color, markersize=2, alpha=0.35)
            ax.plot(filtfilt(b, a, r["loss"]), color=color,
                    label="synchronize every iteration" if r["sync_every"] == 1 else f"every {r['sync_every']} iterations")
        ax.set_ylim(0, None)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Training loss")
        ax.legend()
        ps.title(ax, f"Batch size {batch_size}, learning rate {lr}",
                 f"MNIST, {s['world_size']} processes ({data['preset']} preset)")
    return [ps.save(fig, Path(out_dir) / f"{NAME}.png")]
