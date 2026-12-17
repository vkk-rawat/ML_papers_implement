"""Start N worker processes that form one Gloo process group.

In the paper every DDP process drives one GPU.  Here every process is a CPU worker on
this machine.  The processes rendezvous through a TCP store on ``127.0.0.1`` and talk
through Gloo, which is a real multi-process collective-communication setup, just on a
single host.

Windows note: processes are *spawned*, not forked, so ``fn`` must be a top-level function
of an importable module, and scripts must guard their entry point with
``if __name__ == "__main__":``.
"""
from __future__ import annotations

import os
import queue as queue_mod
import socket
import time
import traceback
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, List, Optional

import psutil
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

#: Physical cores (logical CPUs / 2 for SMT machines); override with MINIDDP_CORES.
PHYSICAL_CORES = int(os.environ.get("MINIDDP_CORES", max(1, (os.cpu_count() or 2) // 2)))


def default_threads(world_size: int) -> int:
    """Intra-op threads per process so that all processes together use the physical cores."""
    return max(1, PHYSICAL_CORES // world_size)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init_process_group(rank: int, world_size: int, port: int, timeout_s: float = 60.0, backend: str = "gloo") -> None:
    dist.init_process_group(
        backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )


@dataclass
class RankError:
    """Returned in place of a result when a rank raised an exception."""

    rank: int
    traceback: str

    def __str__(self) -> str:
        return f"[rank {self.rank}]\n{self.traceback}"


class DistributedRunError(RuntimeError):
    def __init__(self, errors: List[RankError]):
        self.errors = errors
        super().__init__("\n".join(str(e) for e in errors))


class MemoryPressureError(RuntimeError):
    """The machine ran out of free RAM while the workers ran, so they were stopped.

    Without this guard an oversized run does not fail: Windows pages the workers' memory
    to disk and one iteration takes minutes instead of a second.
    """


#: Default floor for system-available RAM while workers run (MB); override with MINIDDP_MIN_FREE_MB.
MIN_FREE_MB = float(os.environ.get("MINIDDP_MIN_FREE_MB", 256))


def available_memory_mb() -> float:
    return psutil.virtual_memory().available / 2**20


def _to_picklable(obj: Any) -> Any:
    """Tensors -> numpy arrays, so results travel by value (not via shared memory)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().copy()
    if isinstance(obj, dict):
        return {k: _to_picklable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_picklable(v) for v in obj)
    return obj


def _worker_entry(rank, world_size, port, threads, timeout_s, fn, args, kwargs, result_queue):
    torch.set_num_threads(threads)
    try:
        init_process_group(rank, world_size, port, timeout_s)
        result = fn(rank, world_size, *args, **kwargs)
        result_queue.put((rank, True, _to_picklable(result)))
    except BaseException:  # report everything, including KeyboardInterrupt, to the parent
        result_queue.put((rank, False, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def run_distributed(
    fn: Callable,
    world_size: int,
    *args,
    threads: Optional[int] = None,
    timeout_s: float = 60.0,
    raise_on_error: bool = True,
    deadline_s: Optional[float] = None,
    min_free_mb: Optional[float] = MIN_FREE_MB,
    memory_grace_s: float = 10.0,
    **kwargs,
) -> List[Any]:
    """Run ``fn(rank, world_size, *args, **kwargs)`` in ``world_size`` processes.

    Each process joins a Gloo process group (``timeout_s`` is the collective timeout)
    and uses ``threads`` intra-op threads (default: physical cores / world size).

    Returns the per-rank return values, indexed by rank.  Tensors inside them are
    converted to numpy arrays.  If a rank raises, a :class:`DistributedRunError` is
    raised, unless ``raise_on_error=False``; then that rank's entry is a
    :class:`RankError`.  ``deadline_s`` optionally bounds the total wall time: on expiry
    the workers are terminated and ``TimeoutError`` is raised.

    Memory guard: if system-available RAM stays below ``min_free_mb`` for
    ``memory_grace_s`` seconds, the workers are terminated and
    :class:`MemoryPressureError` is raised (``min_free_mb=None`` disables the guard).
    """
    # Silence c10d's harmless "client socket failed to connect" retries on Windows.
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    threads = threads or default_threads(world_size)
    port = find_free_port()
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_entry,
            args=(rank, world_size, port, threads, timeout_s, fn, args, kwargs, result_queue),
        )
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()

    results: dict = {}
    start = time.monotonic()
    low_since: Optional[float] = None
    finished = False
    try:
        while len(results) < world_size:
            try:
                rank, ok, payload = result_queue.get(timeout=0.5)
                results[rank] = payload if ok else RankError(rank, payload)
                continue
            except queue_mod.Empty:
                pass
            now = time.monotonic()
            if deadline_s is not None and now - start > deadline_s:
                raise TimeoutError(f"run_distributed: no result after {deadline_s:.0f}s")
            if min_free_mb is not None:
                free = available_memory_mb()
                if free >= min_free_mb:
                    low_since = None
                elif low_since is None:
                    low_since = now
                elif now - low_since > memory_grace_s:
                    raise MemoryPressureError(
                        f"run_distributed: only {free:.0f} MB of RAM left for {memory_grace_s:.0f}s with "
                        f"{world_size} workers running; stopped them before the machine starts swapping. "
                        f"Use fewer processes or a smaller model, or free memory.")
            if all(not p.is_alive() for p in procs):
                # Everyone exited: drain whatever is still in the pipe, then stop.
                while len(results) < world_size:
                    try:
                        rank, ok, payload = result_queue.get(timeout=1.0)
                        results[rank] = payload if ok else RankError(rank, payload)
                    except queue_mod.Empty:
                        break
                break
        finished = True
    finally:
        # Normal exit: give the workers time to tear down their process group.  On a
        # deadline, memory guard or Ctrl-C, stop them at once.
        for p in procs:
            p.join(timeout=30 if finished else 0.5)
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    out: List[Any] = []
    for rank in range(world_size):
        if rank in results:
            out.append(results[rank])
        else:
            out.append(RankError(rank, f"process exited with code {procs[rank].exitcode} without reporting a result"))
    errors = [r for r in out if isinstance(r, RankError)]
    if errors and raise_on_error:
        raise DistributedRunError(errors)
    return out
