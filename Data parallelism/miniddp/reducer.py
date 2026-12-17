"""The gradient reducer: the core of DDP (paper §3.2 and §4.2, Algorithm 1).

PyTorch implements this part in C++ (``reducer.cpp``).  MiniDDP implements the same
algorithm in plain Python so that every step can be read, tested and timed:

=====================================  ==============================================
Paper                                  Here
=====================================  ==============================================
Parameter-to-bucket mapping (§4.2),    :func:`compute_bucket_assignment`,
Alg. 1 line 4                          ``Reducer.__init__``
One autograd hook per parameter        ``Reducer.__init__`` registers
(§4.2), Alg. 1 lines 5-7               ``register_post_accumulate_grad_hook``
autograd_hook, Alg. 1 lines 12-19      :meth:`Reducer._autograd_hook`,
                                       :meth:`Reducer._mark_variable_ready`
Launch AllReduce on ready buckets,     :meth:`Reducer._launch_ready_buckets_in_order`
strictly in order (§3.2.3, Fig. 3a)
Wait + write back (Alg. 1 l. 20-21     :meth:`Reducer._finalize_backward`
and the "additional finalizing step")
Unused parameters (§3.2.3, Fig. 3b),   :meth:`Reducer.prepare_for_backward`
Alg. 1 line 10                         (graph traversal)
Globally unused bitmap (§3.2.3, §4.2)  ``_local_used`` + one extra AllReduce
Replenish pending counts (§4.2)        :meth:`Reducer.prepare_for_backward`
=====================================  ==============================================
"""
from __future__ import annotations

import functools
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch
from torch.autograd import Variable

from .process_group import ProcessGroupAdapter

MB = 1024 * 1024


@dataclass
class Bucket:
    """A flat buffer that holds the gradients of several parameters (§3.2.2).

    One bucket is reduced with exactly one AllReduce call.
    """

    index: int
    param_indices: List[int]          # indices into Reducer.params, in bucket order
    offsets: List[int]                # element offset of each parameter inside ``buffer``
    numels: List[int]
    buffer: torch.Tensor              # contiguous 1-D storage, same dtype/device as the params
    views: List[torch.Tensor]         # buffer[offset : offset + numel], one per parameter
    pending: int = 0                  # gradients still missing in the current iteration
    work: Optional[object] = None     # handle of the asynchronous AllReduce
    launched: bool = False

    @property
    def nbytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()


def compute_bucket_assignment(params: Sequence[torch.Tensor], bucket_cap_bytes: int) -> List[List[int]]:
    """Map parameters to buckets (Alg. 1 line 4; §4.2 "Parameter-to-Bucket Mapping").

    * Parameters are visited in the **reverse** order of ``model.parameters()``.  Layers
      are usually registered in the order the forward pass calls them, so the backward
      pass produces gradients in roughly the reverse order (§3.2.3).
    * A bucket only holds parameters of one dtype and device, so it can be a single
      contiguous tensor stored next to the parameters (§4.2).
    * A bucket is closed *before* it would exceed ``bucket_cap_bytes``.  A parameter
      bigger than the cap gets a bucket of its own, so ``bucket_cap_bytes == 0`` means
      one AllReduce per parameter, the paper's "0 MB" baseline (§5.2).

    Returns the buckets as lists of parameter indices, in the order in which they are
    expected to become ready.  Buckets are always reduced in this order.
    """
    if bucket_cap_bytes < 0:
        raise ValueError("bucket_cap_bytes must be >= 0")
    open_buckets: dict = {}          # (dtype, device) -> [indices, size_in_bytes]
    closed: List[List[int]] = []
    for i in reversed(range(len(params))):
        p = params[i]
        key = (p.dtype, p.device)
        nbytes = p.numel() * p.element_size()
        cur = open_buckets.get(key)
        if cur is not None and cur[1] + nbytes > bucket_cap_bytes:
            closed.append(cur[0])
            cur = None
        if cur is None:
            cur = [[], 0]
            open_buckets[key] = cur
        cur[0].append(i)
        cur[1] += nbytes
    closed.extend(c[0] for c in open_buckets.values())
    # A bucket's position is that of its first (= most recently registered) parameter.
    closed.sort(key=lambda idxs: -idxs[0])
    return closed


def find_tensors(obj) -> List[torch.Tensor]:
    """Collect every tensor inside a (possibly nested) forward() output."""
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return [t for item in obj for t in find_tensors(item)]
    if isinstance(obj, dict):
        return [t for item in obj.values() for t in find_tensors(item)]
    return []


_EXPECTED_FINISHED_MSG = (
    "MiniDDP: expected to have finished reduction in the prior iteration before starting a "
    "new one.  The previous backward pass did not complete gradient reduction, which usually "
    "means some parameters were not used in producing the loss (paper §3.2.3, Fig. 3b).  "
    "Pass find_unused_parameters=True, or make sure every forward() output takes part in the loss."
)

_MARKED_TWICE_MSG = (
    "MiniDDP: expected to mark parameter '{name}' ready only once in this backward pass.  "
    "It was considered unused by the forward() graph traversal, but later received a gradient "
    "anyway.  This happens when a parameter is used outside the wrapped module's forward()."
)

_UNUSED_MSG = (
    "MiniDDP: {n_buckets} gradient bucket(s) never became ready during this backward pass, so "
    "their AllReduce was never launched.  These parameters did not receive gradients: {names}.  "
    "In real DDP this makes training hang or error (paper §3.2.3, Fig. 3b): the bucket waits for a "
    "gradient that never comes.  Fix: construct MiniDDP(..., find_unused_parameters=True), or make "
    "sure every parameter takes part in computing the loss."
)


class Reducer:
    """Buckets gradients and all-reduces them, overlapping communication with backward.

    Args:
        params: trainable parameters, in ``model.parameters()`` order.
        names: their qualified names (used in error messages and reports).
        comm: the process group to communicate through (see ``process_group.py``).
        bucket_cap_bytes: maximum bucket size (``bucket_cap_mb`` in DDP's API).
        find_unused_parameters: traverse the autograd graph after every forward to find
            parameters that will not receive gradients (§3.2.3).
        overlap: launch each bucket's AllReduce as soon as the bucket is ready (DDP's
            behaviour).  ``False`` is an ablation: all buckets are reduced after the
            backward pass, as in the naive solution (§3.2.1).
        unsafe_ignore_bucket_order: launch each bucket the moment it is ready, even if
            earlier buckets are not.  This deliberately breaks the ordering rule to
            reproduce Fig. 3(a).  Demonstration only.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        names: Sequence[str],
        comm: ProcessGroupAdapter,
        bucket_cap_bytes: int,
        find_unused_parameters: bool = False,
        overlap: bool = True,
        unsafe_ignore_bucket_order: bool = False,
    ):
        self.params = list(params)
        self.names = list(names)
        self.comm = comm
        self.world_size = comm.size()
        self.bucket_cap_bytes = int(bucket_cap_bytes)
        self.find_unused_parameters = find_unused_parameters
        self.overlap = overlap
        self.unsafe_ignore_bucket_order = unsafe_ignore_bucket_order
        n = len(self.params)
        self._param_index = {id(p): i for i, p in enumerate(self.params)}

        # ---- Parameter-to-bucket mapping (§4.2, Alg. 1 line 4) -----------------------
        self.buckets: List[Bucket] = []
        self.locator: List[tuple] = [None] * n      # param index -> (bucket index, position)
        for b_idx, idxs in enumerate(compute_bucket_assignment(self.params, self.bucket_cap_bytes)):
            numels = [self.params[i].numel() for i in idxs]
            offsets = list(itertools.accumulate([0] + numels[:-1]))
            first = self.params[idxs[0]]
            # Buckets live on the same device as their parameters (§4.2).
            buffer = torch.zeros(sum(numels), dtype=first.dtype, device=first.device)
            views = [buffer.narrow(0, o, k) for o, k in zip(offsets, numels)]
            self.buckets.append(Bucket(b_idx, list(idxs), offsets, numels, buffer, views))
            for pos, i in enumerate(idxs):
                self.locator[i] = (b_idx, pos)

        # ---- One hook per parameter (§4.2 "Autograd Hook", Alg. 1 lines 5-7) ----------
        # A post-accumulate-grad hook fires right after autograd has accumulated the
        # parameter's gradient into ``param.grad``.  This is the Python counterpart of
        # the post-hook on the gradient accumulator that the paper describes.
        self._hook_handles = [
            p.register_post_accumulate_grad_hook(functools.partial(self._autograd_hook, i))
            for i, p in enumerate(self.params)
        ]

        # ---- Per-iteration state ---------------------------------------------------------
        self.expect_autograd_hooks = False   # set by prepare_for_backward (i.e. by forward)
        self.require_finalize = False        # True from the first ready mark until finalize
        self.next_bucket = 0                 # first bucket whose AllReduce is not launched yet
        self._ready = [False] * n
        self._num_ready = 0
        self._unused: List[int] = []
        self._has_marked_unused = False
        self._finalize_queued = False
        # Bitmap of locally used parameters.  Hooks set it even inside no_sync(), so it
        # accumulates over skipped iterations and is reset only after a synchronization.
        self._local_used = [0] * n
        self._bitmap: Optional[torch.Tensor] = None
        self._bitmap_work = None
        self._t0 = 0.0

        # ---- Instrumentation (used by examples, tests and experiments) -----------------
        self.ready_times = [math.nan] * n    # seconds from forward to "ready", per parameter
        self.launch_order: List[int] = []    # bucket indices in launch order (last iteration)
        self.last_stats: dict = {}
        self.num_allreduce_calls = 0         # total AllReduce calls issued (buckets + bitmap)
        # Set trace=True to record, per bucket, when it became ready, when its AllReduce
        # was launched and when it completed (seconds since the forward pass).
        self.trace = False
        self.bucket_trace: List[dict] = []

    # ------------------------------------------------------------------ forward side ---
    def prepare_for_backward(self, outputs: Sequence[torch.Tensor]) -> None:
        """Called at the end of every forward that expects a synchronized backward.

        * Replenishes the pending-gradient count of every bucket (§4.2).
        * If ``find_unused_parameters``: walks the autograd graph from the outputs to the
          parameters that took part.  Every other parameter is later marked ready without
          waiting for its hook (Alg. 1 line 10).
        """
        if self.require_finalize:
            self.require_finalize = False
            raise RuntimeError(_EXPECTED_FINISHED_MSG)
        n = len(self.params)
        self.expect_autograd_hooks = True
        self.next_bucket = 0
        for b in self.buckets:
            b.pending = len(b.param_indices)
            b.work = None
            b.launched = False
        self._ready = [False] * n
        self._num_ready = 0
        self._unused = []
        self._has_marked_unused = False
        self._finalize_queued = False
        self._bitmap = None
        self._bitmap_work = None
        self.ready_times = [math.nan] * n
        self.launch_order = []
        self._t0 = time.perf_counter()
        self.last_stats = {"t_prepare": self._t0}
        if self.trace:
            self.bucket_trace = [
                {"bucket": b.index, "megabytes": b.nbytes / MB, "t_ready": math.nan, "t_launch": math.nan,
                 "t_done": math.nan}
                for b in self.buckets
            ]
        if self.find_unused_parameters and outputs:
            used = self._find_used_param_indices(outputs)
            self._unused = [i for i in range(n) if i not in used]
            self.last_stats["num_unused"] = len(self._unused)

    def _find_used_param_indices(self, outputs: Sequence[torch.Tensor]) -> set:
        """Traverse ``grad_fn -> next_functions`` from the outputs (Alg. 1 line 10).

        Every parameter that receives a gradient is reached through its gradient
        accumulator node (``AccumulateGrad``), which exposes the parameter as
        ``.variable``.
        """
        stack = [t.grad_fn for t in outputs if t.grad_fn is not None]
        seen: dict = {}   # id -> node; holding the node keeps its Python wrapper (and id) alive
        used = set()
        while stack:
            fn = stack.pop()
            if id(fn) in seen:
                continue
            seen[id(fn)] = fn
            var = getattr(fn, "variable", None)
            if var is not None:
                idx = self._param_index.get(id(var))
                if idx is not None:
                    used.add(idx)
            for nxt, _ in fn.next_functions:
                if nxt is not None:
                    stack.append(nxt)
        return used

    # ----------------------------------------------------------------- backward side ---
    def _autograd_hook(self, index: int, param: torch.Tensor) -> None:
        """Alg. 1 ``autograd_hook(param_index)``: ``param.grad`` has just been computed."""
        self._local_used[index] = 1          # this parameter took part in this iteration
        if not self.expect_autograd_hooks:
            # Inside no_sync() (§3.2.4), or the forward ran without a synchronized backward:
            # the gradient simply stays (accumulates) in param.grad.  No communication.
            return
        if not self._finalize_queued:
            # Arrange for _finalize_backward to run once the whole backward pass is done.
            # This is how DDP gets control at the end of loss.backward() without the user
            # calling anything (the "interceptive" API of §3.1).
            self._finalize_queued = True
            self.last_stats["t_first_hook"] = time.perf_counter()
            Variable._execution_engine.queue_callback(self._finalize_backward)
        if self.find_unused_parameters and not self._has_marked_unused:
            # Parameters the forward graph did not reach will never fire a hook.  Mark them
            # ready now (as PyTorch's reducer does, at the first hook of the backward pass)
            # so that their buckets do not wait forever (Fig. 3b).
            self._has_marked_unused = True
            for u in self._unused:
                self._mark_variable_ready(u)
        self._mark_variable_ready(index)

    def _mark_variable_ready(self, index: int) -> None:
        if self._ready[index]:
            raise RuntimeError(_MARKED_TWICE_MSG.format(name=self.names[index]))
        self._ready[index] = True
        self.require_finalize = True
        now = time.perf_counter()
        self.ready_times[index] = now - self._t0
        b_idx, pos = self.locator[index]
        bucket = self.buckets[b_idx]
        grad = self.params[index].grad
        if grad is not None:
            # Alg. 1 lines 15-16: copy the gradient into its slot in the bucket.  For a
            # parameter unused in *this* backward, an existing .grad is kept: it may
            # hold gradients accumulated in earlier no_sync() iterations.
            bucket.views[pos].copy_(grad.reshape(-1))
        else:
            bucket.views[pos].zero_()        # unused parameter without a gradient
        self._num_ready += 1
        if self._num_ready == len(self.params):
            self.last_stats["t_all_ready"] = now
        bucket.pending -= 1
        if bucket.pending == 0:
            if self.trace:
                self.bucket_trace[b_idx]["t_ready"] = now - self._t0
            # Pre-scale so that the SUM computed by AllReduce is the global AVERAGE
            # (PyTorch's reducer also divides before the AllReduce).
            bucket.buffer.div_(self.world_size)
            if self.unsafe_ignore_bucket_order:
                self._launch(bucket)          # WRONG on purpose: reproduces Fig. 3(a)
            elif self.overlap:
                self._launch_ready_buckets_in_order()

    def _launch_ready_buckets_in_order(self) -> None:
        """Launch AllReduce for consecutive ready buckets (Alg. 1 line 19, §3.2.3).

        AllReduce is a collective: the i-th call on every process is matched with the
        i-th call on every other process.  If processes launched buckets in different
        orders, they would add up unrelated gradients (Fig. 3a).  So every process uses
        the same bucket order and never launches bucket i+1 before bucket i.
        """
        while self.next_bucket < len(self.buckets) and self.buckets[self.next_bucket].pending == 0:
            self._launch(self.buckets[self.next_bucket])
            self.next_bucket += 1
        if self.next_bucket == len(self.buckets):
            self._launch_bitmap()

    def _launch(self, bucket: Bucket) -> None:
        if "t_first_launch" not in self.last_stats:
            self.last_stats["t_first_launch"] = time.perf_counter()
        bucket.work = self.comm.allreduce(bucket.buffer)
        bucket.launched = True
        self.launch_order.append(bucket.index)
        self.num_allreduce_calls += 1
        if self.trace:
            entry = self.bucket_trace[bucket.index]
            entry["t_launch"] = time.perf_counter() - self._t0
            t0 = self._t0

            def _record_done(_fut, entry=entry, t0=t0):
                entry["t_done"] = time.perf_counter() - t0

            bucket.work.get_future().then(_record_done)

    def _launch_bitmap(self) -> None:
        """One extra AllReduce of the local-usage bitmap (§3.2.3, §4.2).

        It cannot be merged into a gradient bucket because its element type (int32)
        differs.  The cost is paid only when ``find_unused_parameters=True``.
        """
        if not self.find_unused_parameters or self._bitmap_work is not None:
            return
        self._bitmap = torch.tensor(self._local_used, dtype=torch.int32)
        self._bitmap_work = self.comm.allreduce(self._bitmap)
        self.num_allreduce_calls += 1

    def _finalize_backward(self) -> None:
        """Runs once, right after the backward pass (queued by the first hook).

        Waits for every AllReduce, then writes the averaged gradients back into
        ``param.grad``, so ``optimizer.step()`` sees them as if DDP did not exist.
        """
        stats = self.last_stats
        stats["t_finalize_start"] = time.perf_counter()
        self.expect_autograd_hooks = False
        not_ready = [b for b in self.buckets if b.pending > 0]
        if not_ready:
            missing = [self.names[i] for i in range(len(self.params)) if not self._ready[i]]
            self.require_finalize = False
            raise RuntimeError(_UNUSED_MSG.format(n_buckets=len(not_ready), names=missing))

        if self.unsafe_ignore_bucket_order:
            for b in self.buckets:
                if not b.launched:
                    self._launch(b)
            self._launch_bitmap()
        else:
            # With overlap=True everything has been launched already.  With overlap=False
            # (the ablation) all communication starts only now, after the backward pass.
            self._launch_ready_buckets_in_order()

        for b in self.buckets:            # Alg. 1 line 21: block waiting for all AllReduce ops
            b.work.wait()
        stats["t_comm_done"] = time.perf_counter()

        global_used = None
        if self.find_unused_parameters:
            self._bitmap_work.wait()
            global_used = self._bitmap.tolist()   # number of processes that used each param

        with torch.no_grad():
            for b in self.buckets:
                for i, view in zip(b.param_indices, b.views):
                    if global_used is not None and global_used[i] == 0:
                        # Unused on *every* process: keep .grad untouched (e.g. None), so the
                        # optimizer can tell it did not take part (§3.2.3).
                        continue
                    p = self.params[i]
                    if p.grad is None:
                        p.grad = view.view_as(p).clone()
                    else:
                        p.grad.copy_(view.view_as(p))

        self._local_used = [0] * len(self.params)   # the bitmap is reset only after a sync
        self.require_finalize = False
        stats["t_finalize_end"] = time.perf_counter()
        stats["num_buckets"] = len(self.buckets)

    # ---------------------------------------------------------------------- helpers ---
    def bucket_summary(self) -> List[dict]:
        """Human-readable description of the bucket layout."""
        return [
            {
                "bucket": b.index,
                "num_params": len(b.param_indices),
                "megabytes": b.nbytes / MB,
                "params": [self.names[i] for i in b.param_indices],
            }
            for b in self.buckets
        ]

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []
