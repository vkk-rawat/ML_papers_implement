"""The process launcher: error reporting, the wall-clock deadline and the memory guard."""
import time

import psutil
import pytest
import torch.distributed as dist

from miniddp import DistributedRunError, MemoryPressureError, RankError, run_distributed


def rank_info_worker(rank, world_size):
    return {"rank": rank, "world": world_size, "pg_world": dist.get_world_size()}


def failing_worker(rank, world_size):
    if rank == 1:
        raise ValueError("boom from rank 1")
    return rank


def sleepy_worker(rank, world_size, seconds):
    time.sleep(seconds)
    return rank


def _assert_children_gone(before):
    """No worker process outlives run_distributed."""
    time.sleep(0.5)
    now = {p.pid for p in psutil.Process().children(recursive=True)}
    assert not (now - before), f"leftover worker processes: {now - before}"


def test_results_are_indexed_by_rank():
    out = run_distributed(rank_info_worker, 3)
    assert out == [{"rank": r, "world": 3, "pg_world": 3} for r in range(3)]


def test_rank_error_is_reported_with_its_traceback():
    with pytest.raises(DistributedRunError) as exc:
        run_distributed(failing_worker, 2)
    assert [e.rank for e in exc.value.errors] == [1]
    assert "boom from rank 1" in exc.value.errors[0].traceback
    out = run_distributed(failing_worker, 2, raise_on_error=False)
    assert out[0] == 0 and isinstance(out[1], RankError)


def test_deadline_stops_the_workers():
    before = {p.pid for p in psutil.Process().children(recursive=True)}
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        run_distributed(sleepy_worker, 2, 60, deadline_s=2)
    assert time.monotonic() - t0 < 30
    _assert_children_gone(before)


def test_memory_guard_stops_the_workers():
    # A floor no machine can meet triggers the guard as soon as the grace period ends.
    before = {p.pid for p in psutil.Process().children(recursive=True)}
    t0 = time.monotonic()
    with pytest.raises(MemoryPressureError, match="RAM"):
        run_distributed(sleepy_worker, 2, 60, min_free_mb=1e12, memory_grace_s=1.0)
    assert time.monotonic() - t0 < 30
    _assert_children_gone(before)
