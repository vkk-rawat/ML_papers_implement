"""Collective-communication layer (paper §3.3).

DDP never calls NCCL, Gloo or MPI directly.  It talks to a *ProcessGroup*: one object
that offers the same collective API whichever library sits underneath, so the same
DDP code runs on every backend.  MiniDDP needs only two collectives:

* **AllReduce** (sum) for gradient buckets and for the unused-parameter bitmap;
* **Broadcast** for the initial model state and for buffers such as BatchNorm stats.

``RoundRobinProcessGroup`` (§3.3, evaluated in §5.4) composes ``k`` process groups and
hands successive collectives to them in round-robin order.  Up to ``k`` collectives can
then be in flight on independent channels (for Gloo: independent worker threads and TCP
connections), which helps when a single group cannot saturate the link.  PyTorch 1.5
shipped this as ``torch.distributed._round_robin_process_groups``; that helper has since
been removed from PyTorch, so it is re-implemented here in a few lines.

Every group used here spans *all* ranks, so group ranks equal global ranks.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class ProcessGroupAdapter:
    """Thin wrapper so the reducer talks to any process group the same way.

    ``group=None`` means the default (WORLD) group created by ``init_process_group``.
    All collectives are launched asynchronously and return a ``Work`` handle whose
    ``wait()`` blocks until the collective has finished.
    """

    def __init__(self, group: Optional[dist.ProcessGroup] = None):
        self.group = group

    def size(self) -> int:
        return dist.get_world_size(self.group)

    def rank(self) -> int:
        return dist.get_rank(self.group)

    def allreduce(self, tensor: torch.Tensor):
        """In-place, asynchronous SUM-AllReduce of ``tensor``."""
        return dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.group, async_op=True)

    def broadcast(self, tensor: torch.Tensor, src: int = 0):
        """In-place, asynchronous broadcast of ``tensor`` from global rank ``src``."""
        return dist.broadcast(tensor, src=src, group=self.group, async_op=True)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={self.size()})"


class RoundRobinProcessGroup(ProcessGroupAdapter):
    """Dispatch collectives to ``num_groups`` process groups in round-robin order (§3.3).

    Collectives must still be issued in the same order on every rank.  DDP guarantees
    this: buckets are reduced in a fixed order, so the i-th collective on every rank
    goes to the same underlying group ``i mod num_groups``.

    Creating the groups is itself a collective call, so every rank must construct a
    ``RoundRobinProcessGroup`` with the same ``num_groups`` at the same point.
    """

    def __init__(self, num_groups: int, backend: str = "gloo"):
        if num_groups < 1:
            raise ValueError("num_groups must be >= 1")
        groups = [dist.new_group(backend=backend) for _ in range(num_groups)]
        super().__init__(groups[0])
        self.groups = groups
        self._next = 0

    def _pick(self) -> dist.ProcessGroup:
        group = self.groups[self._next]
        self._next = (self._next + 1) % len(self.groups)
        return group

    def allreduce(self, tensor: torch.Tensor):
        return dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._pick(), async_op=True)

    def broadcast(self, tensor: torch.Tensor, src: int = 0):
        return dist.broadcast(tensor, src=src, group=self._pick(), async_op=True)

    def __repr__(self) -> str:
        return f"RoundRobinProcessGroup(num_groups={len(self.groups)}, size={self.size()})"


def as_adapter(process_group) -> ProcessGroupAdapter:
    """Accept ``None``, a ``torch.distributed`` group, or an adapter; return an adapter."""
    if isinstance(process_group, ProcessGroupAdapter):
        return process_group
    return ProcessGroupAdapter(process_group)


@torch.no_grad()
def broadcast_coalesced(tensors: Iterable[torch.Tensor], comm: ProcessGroupAdapter, src: int = 0) -> None:
    """Overwrite every tensor with rank ``src``'s value, using one broadcast per dtype.

    Packing many small tensors into one flat buffer gives fewer, larger messages.  This
    is the same lesson that motivates gradient bucketing (§3.2.2), applied to the
    model-state and buffer broadcasts.
    """
    groups: dict = {}
    for t in tensors:
        groups.setdefault((t.dtype, t.device), []).append(t)
    pending = []
    for ts in groups.values():
        flat = _flatten_dense_tensors([t.detach() for t in ts])
        pending.append((comm.broadcast(flat, src), flat, ts))
    for work, flat, ts in pending:
        work.wait()
        for t, synced in zip(ts, _unflatten_dense_tensors(flat, ts)):
            t.copy_(synced)
