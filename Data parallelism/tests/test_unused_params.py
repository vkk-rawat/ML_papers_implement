"""Unused parameters (§3.2.3 second caveat, Fig. 3b) and the globally-unused bitmap.

* A parameter unused on *every* rank keeps ``.grad is None`` (the optimizer can tell).
* A parameter used on *some* ranks gets the correct average on *every* rank.
* Without ``find_unused_parameters`` the skipped bucket never becomes ready: MiniDDP
  raises, and when only some ranks skip it, the others block until the timeout
  (the "hang" of Fig. 3b).
* With ``no_sync``, a gradient accumulated in an earlier micro-batch is kept even if
  the parameter is unused in the synchronized micro-batch (the bitmap accumulates).
"""
import numpy as np
import pytest
import torch

from miniddp import MiniDDP, RankError, run_distributed
from miniddp.models import BranchyNet

PER_RANK = 3
D_IN, D_OUT = 8, 4
NAMES = ["trunk.weight", "trunk.bias", "branch.weight", "branch.bias", "head.weight", "head.bias"]


def make_model():
    torch.manual_seed(0)
    return BranchyNet(D_IN, 16, D_OUT, dtype=torch.float64)


def data(world_size, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(world_size * PER_RANK, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(world_size * PER_RANK, D_OUT, generator=g, dtype=torch.float64)
    return x, y


def chunk(t, rank):
    return t[rank * PER_RANK:(rank + 1) * PER_RANK]


def loss_fn(out, y):
    return ((out - y) ** 2).mean()


def grads_of(model):
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}


# --------------------------------------------------------------------------- worker --
def scenarios_worker(rank, world_size):
    out = {}

    # A: branch unused on every rank -> branch grads stay None everywhere
    model = make_model()
    ddp = MiniDDP(model, find_unused_parameters=True, bucket_cap_mb=0.0005)
    x, y = data(world_size, 1)
    loss_fn(ddp(chunk(x, rank), use_branch=False), chunk(y, rank)).backward()
    out["A"] = grads_of(model)
    out["A_calls"] = ddp.reducer.num_allreduce_calls

    # B: branch used on rank 0 only -> every rank gets the average (rank 0's grad / N)
    model = make_model()
    ddp = MiniDDP(model, find_unused_parameters=True, bucket_cap_mb=0.0005)
    x, y = data(world_size, 2)
    loss_fn(ddp(chunk(x, rank), use_branch=(rank == 0)), chunk(y, rank)).backward()
    out["B"] = grads_of(model)

    # E: no_sync micro-batch uses the branch, the synchronized micro-batch does not
    model = make_model()
    ddp = MiniDDP(model, find_unused_parameters=True, bucket_cap_mb=0.0005)
    x1, y1 = data(world_size, 3)
    x2, y2 = data(world_size, 4)
    with ddp.no_sync():
        loss_fn(ddp(chunk(x1, rank), use_branch=True), chunk(y1, rank)).backward()
    loss_fn(ddp(chunk(x2, rank), use_branch=False), chunk(y2, rank)).backward()
    out["E"] = grads_of(model)

    # C: branch unused everywhere, find_unused_parameters=False -> clear error on all ranks
    model = make_model()
    ddp = MiniDDP(model, find_unused_parameters=False)
    x, y = data(world_size, 5)
    try:
        loss_fn(ddp(chunk(x, rank), use_branch=False), chunk(y, rank)).backward()
        out["C"] = None
    except RuntimeError as e:
        out["C"] = str(e)
    return out


def partial_unused_worker(rank, world_size):
    """D: branch used on rank 0 only, without find_unused_parameters.

    Rank 0 launches the bucket and waits for peers that never join (Fig. 3b "hang");
    the other ranks raise.  Every rank must end with an error (no silent success).
    """
    model = make_model()
    ddp = MiniDDP(model, find_unused_parameters=False)
    x, y = data(world_size, 6)
    loss_fn(ddp(chunk(x, rank), use_branch=(rank == 0)), chunk(y, rank)).backward()
    return "finished"


# ------------------------------------------------------------------------ reference --
def reference_average(world_size, seed, use_branch_for_rank):
    """(1/N) * sum_r grad(loss_r), with a missing gradient counted as 0 (None if all missing)."""
    x, y = data(world_size, seed)
    total = {n: None for n in NAMES}
    for r in range(world_size):
        model = make_model()
        loss_fn(model(chunk(x, r), use_branch=use_branch_for_rank(r)), chunk(y, r)).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                total[n] = p.grad.clone() if total[n] is None else total[n] + p.grad
    return {n: (None if g is None else (g / world_size).numpy()) for n, g in total.items()}


def reference_no_sync(world_size):
    x1, y1 = data(world_size, 3)
    x2, y2 = data(world_size, 4)
    total = {n: None for n in NAMES}
    for r in range(world_size):
        model = make_model()
        loss_fn(model(chunk(x1, r), use_branch=True), chunk(y1, r)).backward()
        loss_fn(model(chunk(x2, r), use_branch=False), chunk(y2, r)).backward()
        for n, p in model.named_parameters():
            total[n] = p.grad.clone() if total[n] is None else total[n] + p.grad
    return {n: (g / world_size).numpy() for n, g in total.items()}


def assert_grads_match(got, expected, msg):
    for n in NAMES:
        if expected[n] is None:
            assert got[n] is None, f"{msg}: {n} should have no gradient"
        else:
            assert got[n] is not None, f"{msg}: {n} lost its gradient"
            np.testing.assert_allclose(got[n], expected[n], rtol=0, atol=1e-12, err_msg=f"{msg}: {n}")


@pytest.fixture(scope="module", params=[2, 3], ids=lambda w: f"world{w}")
def scenario_results(request):
    world = request.param
    return world, run_distributed(scenarios_worker, world, timeout_s=60, deadline_s=240)


def test_unused_everywhere_keeps_grad_none(scenario_results):
    world, results = scenario_results
    expected = reference_average(world, 1, lambda r: False)
    assert expected["branch.weight"] is None
    for rank, res in enumerate(results):
        assert_grads_match(res["A"], expected, f"A rank {rank}")
        # one bucket per parameter (tiny cap) + one bitmap AllReduce
        assert res["A_calls"] == len(NAMES) + 1


def test_used_on_some_ranks_is_averaged_everywhere(scenario_results):
    world, results = scenario_results
    expected = reference_average(world, 2, lambda r: r == 0)
    for rank, res in enumerate(results):
        assert_grads_match(res["B"], expected, f"B rank {rank}")


def test_no_sync_accumulated_gradient_survives_unused_sync_step(scenario_results):
    world, results = scenario_results
    expected = reference_no_sync(world)
    for rank, res in enumerate(results):
        assert_grads_match(res["E"], expected, f"E rank {rank}")


def test_without_find_unused_parameters_raises_clear_error(scenario_results):
    _, results = scenario_results
    for res in results:
        assert res["C"] is not None
        assert "find_unused_parameters=True" in res["C"]
        assert "branch.weight" in res["C"]


def test_partially_unused_without_detection_never_succeeds_silently():
    results = run_distributed(partial_unused_worker, 2, timeout_s=8, raise_on_error=False, deadline_s=120)
    assert all(isinstance(r, RankError) for r in results), results
    assert "find_unused_parameters=True" in results[1].traceback
