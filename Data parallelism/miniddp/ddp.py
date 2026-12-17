"""MiniDDP: the user-facing module (paper §3.1 "API" and §4.1 "Python Front-end").

Usage, the paper's own example with one name changed (§3.1):

    net = nn.Linear(10, 10)
    net = MiniDDP(net)                     # the only line that differs from local training
    opt = optim.SGD(net.parameters(), lr=0.01)
    out = net(inp)
    nn.MSELoss()(out, exp).backward()      # gradients are averaged across processes here
    opt.step()

The API is **non-intrusive**: MiniDDP is an ``nn.Module`` with the same ``forward`` as
the wrapped model.  It is also **interceptive**:

* the constructor sees the model (to broadcast its state and build the buckets);
* ``forward`` passes through MiniDDP (to broadcast buffers and find unused parameters);
* autograd hooks fire inside ``loss.backward()`` (to reduce gradients).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from .process_group import as_adapter, broadcast_coalesced
from .reducer import MB, Reducer, find_tensors


class MiniDDP(nn.Module):
    """A from-scratch DistributedDataParallel (Algorithm 1 of the paper).

    Args:
        module: the local model replica.
        process_group: ``None`` (default group), a ``torch.distributed`` group, or a
            :class:`~miniddp.process_group.RoundRobinProcessGroup`  (§4.1 knob 1).
        bucket_cap_mb: bucket size cap in MiB; default 25 like PyTorch (§4.1 knob 2).
            0 means one AllReduce per parameter.
        find_unused_parameters: traverse the autograd graph after each forward to detect
            parameters that will not get gradients (§4.1 knob 3, §3.2.3).
        broadcast_buffers: rank 0 is the authority for buffers such as BatchNorm running
            statistics; they are broadcast before the forward pass (§4.1 "Model Buffers").
        overlap: overlap gradient AllReduce with the backward pass (§3.2.3).  ``False``
            reduces all buckets after backward (ablation; with ``bucket_cap_mb=0`` this is
            the naive solution of §3.2.1).
        _unsafe_ignore_bucket_order: demonstration-only switch that breaks the
            bucket-order rule to reproduce Fig. 3(a).  Never use it for training.
    """

    def __init__(
        self,
        module: nn.Module,
        process_group=None,
        bucket_cap_mb: float = 25.0,
        find_unused_parameters: bool = False,
        broadcast_buffers: bool = True,
        overlap: bool = True,
        _unsafe_ignore_bucket_order: bool = False,
    ):
        super().__init__()
        if not dist.is_initialized():
            raise RuntimeError("MiniDDP needs torch.distributed.init_process_group() to be called first")
        self.module = module
        self.comm = as_adapter(process_group)
        self.world_size = self.comm.size()
        self.rank = self.comm.rank()
        self.bucket_cap_mb = bucket_cap_mb
        self.find_unused_parameters = find_unused_parameters
        self.broadcast_buffers = broadcast_buffers
        # Toggled by no_sync(): does the next backward synchronize gradients?
        self.require_backward_grad_sync = True
        # Did the previous iteration synchronize?  If so, broadcast buffers before the next
        # forward (§4.1).
        self.require_forward_param_sync = True

        named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError("MiniDDP: the module has no parameters that require gradients")

        # Alg. 1 lines 2-3: every replica starts from rank 0's model state, so all
        # processes start identical (requirement 1 of §3.2.1).
        broadcast_coalesced(list(module.parameters()) + list(module.buffers()), self.comm, src=0)

        # Alg. 1 lines 4-7: build buckets and install one autograd hook per parameter.
        self.reducer = Reducer(
            params=[p for _, p in named],
            names=[n for n, _ in named],
            comm=self.comm,
            bucket_cap_bytes=int(bucket_cap_mb * MB),
            find_unused_parameters=find_unused_parameters,
            overlap=overlap,
            unsafe_ignore_bucket_order=_unsafe_ignore_bucket_order,
        )

    # ------------------------------------------------------------------------------
    def forward(self, *inputs, **kwargs):
        """Alg. 1 ``forward(inp)``: a thin wrapper around the local model's forward."""
        if self.broadcast_buffers and self.require_forward_param_sync:
            self._sync_buffers()
        output = self.module(*inputs, **kwargs)
        if torch.is_grad_enabled() and self.require_backward_grad_sync:
            self.require_forward_param_sync = True
            outputs = find_tensors(output) if self.find_unused_parameters else []
            self.reducer.prepare_for_backward(outputs)
        else:
            # no_sync() (or evaluation): the next backward will not communicate, so the
            # buffers will not be re-broadcast before the next forward either.
            self.require_forward_param_sync = False
        return output

    @contextmanager
    def no_sync(self):
        """Skip gradient synchronization inside the context (§3.2.4).

        Hooks still run but only record which parameters were used.  Gradients
        accumulate locally in ``param.grad``.  The first backward *outside* the
        context synchronizes everything accumulated so far::

            with ddp.no_sync():
                for inp, exp in zip(inputs, expected_outputs):
                    loss_fn(ddp(inp), exp).backward()       # no communication
            loss_fn(ddp(another_inp), another_exp).backward()  # synchronize
            opt.step()
        """
        old = self.require_backward_grad_sync
        self.require_backward_grad_sync = False
        try:
            yield
        finally:
            self.require_backward_grad_sync = old

    def _sync_buffers(self) -> None:
        """Broadcast buffers (e.g. BatchNorm running mean/var) from rank 0 (§4.1)."""
        buffers = list(self.module.buffers())
        if buffers:
            broadcast_coalesced(buffers, self.comm, src=0)

    # ------------------------------------------------------------------------------
    def bucket_summary(self):
        return self.reducer.bucket_summary()

    def extra_repr(self) -> str:
        return (
            f"world_size={self.world_size}, bucket_cap_mb={self.bucket_cap_mb}, "
            f"num_buckets={len(self.reducer.buckets)}, find_unused_parameters={self.find_unused_parameters}, "
            f"overlap={self.reducer.overlap}"
        )
