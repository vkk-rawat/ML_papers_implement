"""Experiment sizes for each preset, in one place so the time and memory budget stay visible.

Presets:

* ``small``: the run whose numbers the README reports.  2 processes and small models, so
  that it fits in about 1 GB of free RAM and takes about 10 minutes.
* ``quick``: the small models with a handful of steps.  A smoke test: everything runs end to
  end in about 4 minutes, but the numbers are not meaningful.
* ``standard``: closer to the paper: its models (ResNet-50 and a BERT-like model as wide as
  BERT-base) and up to 4 processes.  Not run for the README.
* ``full``: closer still (60M-value AllReduce sweep, 6-layer BERT, 8 processes).  Not run for
  the README.

The models (sizes are parameters and megabytes of float32 gradients):

* ``small``: ResNet-18 (11.7M, 45 MB), and a BERT-like model with 4 layers and hidden size 512
  (17.2M, 66 MB).
* ``standard``: ResNet-50 (25.6M, 98 MB), and a BERT-like model with 4 layers and hidden size
  768 (35.5M, 135 MB).  ``full`` gives the BERT-like model 6 layers (49.7M, 189 MB).

The BERT-like models use a vocabulary of 8,000 tokens instead of BERT's 30,522.  With few
layers, BERT's full word-embedding table would be most of the model (71% of a 4-layer model
with hidden size 256), against 22% in BERT-base.  The table is the first layer, so its gradient
is ready last and cannot be sent during the backward pass: such a model would say little about
BERT.  With 8,000 tokens the embeddings are 25% of the ``small`` model.

The small models get 5 MB buckets instead of PyTorch's default of 25 MB, which would cut them
into only 2 or 3 buckets.  5 MB is the size the paper found best with Gloo (Section 5.2).

Memory decides the largest world size.  In an earlier try 8 ResNet-50 processes pushed this
machine into swapping (3 steps took 30 minutes), so ``standard`` stops at 4 processes, and
:func:`miniddp.run_distributed` stops any run that drains the free RAM.
"""
from __future__ import annotations

import copy

# In the timing experiments (Figs. 6 to 10 and 12, and "official") every setting is measured in
# two passes (see miniddp.bench.measure): ``warmup`` untimed and ``iters`` timed steps per pass.
# Every process gets 1 thread, the way every process has one GPU in the paper.  (In a try with
# 2 threads per process the steps were no faster: most of a step is communication.)
_STANDARD = {
    "models": {"resnet": dict(model="resnet50", image_size=64, batch_size=8),
               "bert": dict(model="bert", seq_len=32, batch_size=4, bert_layers=4, bert_vocab=8000)},
    # Fig. 2(a,b): total AllReduce time vs. values per AllReduce call
    "fig2ab": dict(world_sizes=[2, 4], total_params=20_000_000,
                   chunk_params=[1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000],
                   reps=5),
    # Fig. 2(c,d): when the gradients become ready during backward (one process)
    "fig2cd": dict(model="resnet152", image_size=64, batch_size=8, threads=8, runs=10),
    # Fig. 6: latency breakdown, overlap on vs. off
    "fig6": dict(world_size=4, threads=1, warmup=3, iters=8),
    # Figs. 7 & 8: time per step vs. bucket size (paper: 16 and 32 GPUs)
    "fig7_8": dict(world_sizes=[2, 4], threads=1, warmup=3, iters=10,
                   resnet_caps=[0, 1, 5, 10, 25, 50], bert_caps=[0, 5, 10, 25, 50, 100, 200]),
    # Figs. 9 & 10: more processes, and syncing only every n-th step with no_sync
    # (Fig. 10 uses the ResNet only).  warmup and iters must be multiples of every sync_every: then
    # every setting has synchronized once before the clock starts, and is timed over whole cycles.
    "fig9_10": dict(resnet_world_sizes=[1, 2, 3, 4], bert_world_sizes=[1, 2, 3, 4], threads=1, warmup=8,
                    iters=16, sync_every=[1, 2, 4, 8]),
    # Fig. 11: convergence with no_sync on MNIST.  settings = [per-process batch size, lr];
    # mnist_widths = channel widths of MnistResNet's three stages.
    "fig11": dict(world_size=2, threads=4, iterations=350, settings=[[8, 0.02], [256, 0.06]],
                  sync_every=[1, 2, 4, 8], mnist_widths=[8, 16, 32]),
    # Fig. 12: round-robin process groups (1 = a single group)
    "fig12": dict(round_robin=[1, 3, 5], resnet_world_sizes=[2, 4], bert_world_sizes=[2, 4],
                  threads=1, warmup=3, iters=8),
    # Extra: MiniDDP (Python reducer) vs. torch.nn.parallel.DistributedDataParallel (C++ reducer)
    "official": dict(world_size=4, threads=1, warmup=3, iters=8),
}

_SMALL = copy.deepcopy(_STANDARD)
_SMALL["models"] = {"resnet": dict(model="resnet18", image_size=64, batch_size=8, bucket_cap_mb=5),
                    "bert": dict(model="bert", seq_len=32, batch_size=4, bert_layers=4, bert_hidden=512,
                                 bert_vocab=8000, bucket_cap_mb=5)}
_SMALL["fig2ab"].update(world_sizes=[2], total_params=10_000_000)
_SMALL["fig2cd"].update(runs=5)
_SMALL["fig6"].update(world_size=2, iters=10)
_SMALL["fig7_8"].update(world_sizes=[2], bert_caps=[0, 1, 5, 10, 25, 50, 100])
_SMALL["fig9_10"].update(resnet_world_sizes=[1, 2], bert_world_sizes=[1, 2])
_SMALL["fig11"].update(settings=[[8, 0.02], [64, 0.06]])
_SMALL["fig12"].update(resnet_world_sizes=[2], bert_world_sizes=[2], iters=10)
_SMALL["official"].update(world_size=2, iters=10)

_QUICK = copy.deepcopy(_SMALL)
_QUICK["fig2ab"].update(total_params=1_000_000, chunk_params=[1_000, 10_000, 100_000, 1_000_000], reps=2)
_QUICK["fig2cd"].update(model="resnet18", runs=2)
_QUICK["fig6"].update(warmup=1, iters=2)
_QUICK["fig7_8"].update(warmup=1, iters=2, resnet_caps=[0, 5, 25], bert_caps=[0, 5, 25])
_QUICK["fig9_10"].update(warmup=4, iters=4, sync_every=[1, 4])
_QUICK["fig11"].update(iterations=40, settings=[[8, 0.02], [32, 0.06]], sync_every=[1, 4])
_QUICK["fig12"].update(round_robin=[1, 3], warmup=1, iters=2)
_QUICK["official"].update(warmup=1, iters=2)

_FULL = copy.deepcopy(_STANDARD)
_FULL["models"]["bert"].update(bert_layers=6)
_FULL["fig2ab"].update(total_params=60_000_000)
_FULL["fig2cd"].update(runs=20)
_FULL["fig6"].update(iters=15)
_FULL["fig7_8"].update(iters=15)
_FULL["fig9_10"].update(resnet_world_sizes=[1, 2, 4, 8], bert_world_sizes=[1, 2, 4])
_FULL["fig11"].update(mnist_widths=[16, 32, 64])
_FULL["fig12"].update(resnet_world_sizes=[2, 4, 8], iters=12)
_FULL["official"].update(iters=15)

PRESETS = {"quick": _QUICK, "small": _SMALL, "standard": _STANDARD, "full": _FULL}


def get(preset: str, key: str) -> dict:
    """Return a deep copy of one experiment's settings for ``preset``."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    return copy.deepcopy(PRESETS[preset][key])
