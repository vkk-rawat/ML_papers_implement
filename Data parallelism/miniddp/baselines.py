"""Baselines the paper compares DDP against.

* **Naive DDP** (§3.2.1): one AllReduce per parameter, all after backward.  This is
  ``MiniDDP(model, bucket_cap_mb=0, overlap=False)``.  No separate class is needed.
* **Bucketing without overlap**: ``MiniDDP(model, overlap=False)``.
* **Parameter averaging** (§2.2): implemented below.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from .process_group import as_adapter, broadcast_coalesced


class ParameterAveraging:
    """Train locally, then average the *parameters* across processes (§2.2).

    Every replica runs its own forward, backward and ``optimizer.step()`` on local
    gradients with its own optimizer state.  Every ``period`` steps the parameters are
    all-reduced and divided by the world size.

    The paper rejects this design for two reasons:

    1. It is not mathematically equivalent to local training once the optimizer state
       or the averaging period makes updates non-linear in the gradients.  Examples:
       Adam's per-coordinate normalization, or averaging only every k > 1 steps.
       (For plain SGD and SGD with momentum averaged every step the result happens to
       be identical, because those updates are linear in the gradient.  Our tests show
       this nuance.)
    2. Communication can only start after ``optimizer.step()``, so it can never overlap
       with the backward computation.
    """

    def __init__(self, module: nn.Module, optimizer: torch.optim.Optimizer, process_group=None, period: int = 1):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.module = module
        self.optimizer = optimizer
        self.comm = as_adapter(process_group)
        self.world_size = self.comm.size()
        self.period = period
        self._steps = 0
        broadcast_coalesced(list(module.parameters()) + list(module.buffers()), self.comm, src=0)

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.optimizer.step()          # purely local: local gradients, local optimizer state
        self._steps += 1
        if self._steps % self.period == 0:
            self.average_parameters()

    @torch.no_grad()
    def average_parameters(self) -> None:
        params = [p for p in self.module.parameters()]
        by_dtype: dict = {}
        for p in params:
            by_dtype.setdefault(p.dtype, []).append(p)
        for ps in by_dtype.values():
            flat = _flatten_dense_tensors([p.detach() for p in ps])
            self.comm.allreduce(flat).wait()
            flat.div_(self.world_size)
            for p, avg in zip(ps, _unflatten_dense_tensors(flat, ps)):
                p.copy_(avg)
