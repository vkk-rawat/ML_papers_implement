"""no_sync (§3.2.4), buffer broadcasting (§4.1), and bucket-order safety (§3.2.3, Fig. 3a)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from miniddp import MiniDDP, run_distributed
from miniddp.models import OrderSwapNet, TinyBNNet, ToyMLP

WORLD = 2
PER_RANK = 4
MICRO_BATCHES = 3


# ------------------------------------------------------------------------ no_sync ----
def make_mlp():
    torch.manual_seed(0)
    return ToyMLP((8, 16, 16, 4), dtype=torch.float64)


def micro_batch(m):
    g = torch.Generator().manual_seed(50 + m)
    x = torch.randn(WORLD * PER_RANK, 8, generator=g, dtype=torch.float64)
    y = torch.randn(WORLD * PER_RANK, 4, generator=g, dtype=torch.float64)
    return x, y


def no_sync_worker(rank, world_size):
    model = make_mlp()
    ddp = MiniDDP(model, bucket_cap_mb=0.001)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.1)
    lo, hi = rank * PER_RANK, (rank + 1) * PER_RANK
    calls = []
    with ddp.no_sync():
        for m in range(MICRO_BATCHES - 1):
            x, y = micro_batch(m)
            F.mse_loss(ddp(x[lo:hi]), y[lo:hi]).backward()
            calls.append(ddp.reducer.num_allreduce_calls)
    x, y = micro_batch(MICRO_BATCHES - 1)
    F.mse_loss(ddp(x[lo:hi]), y[lo:hi]).backward()
    calls.append(ddp.reducer.num_allreduce_calls)
    grads = [p.grad.clone() for p in model.parameters()]
    opt.step()
    return dict(calls=calls, grads=grads, num_buckets=len(ddp.reducer.buckets),
                params=[p.detach().clone() for p in model.parameters()])


def no_sync_reference():
    """Local training on all micro-batches: gradients of the global micro-batch losses add up."""
    model = make_mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for m in range(MICRO_BATCHES):
        x, y = micro_batch(m)
        F.mse_loss(model(x), y).backward()
    grads = [p.grad.clone().numpy() for p in model.parameters()]
    opt.step()
    return grads, [p.detach().clone().numpy() for p in model.parameters()]


def test_no_sync_accumulates_locally_then_synchronizes_once():
    results = run_distributed(no_sync_worker, WORLD, timeout_s=60, deadline_s=120)
    ref_grads, ref_params = no_sync_reference()
    for rank, res in enumerate(results):
        # no communication inside no_sync(); one AllReduce per bucket afterwards
        assert res["calls"][:-1] == [0] * (MICRO_BATCHES - 1)
        assert res["calls"][-1] == res["num_buckets"]
        for g, rg in zip(res["grads"], ref_grads):
            np.testing.assert_allclose(g, rg, rtol=0, atol=1e-12, err_msg=f"rank {rank}")
        for p, rp in zip(res["params"], ref_params):
            np.testing.assert_allclose(p, rp, rtol=0, atol=1e-12, err_msg=f"rank {rank}")


# ------------------------------------------------------------------------ buffers ----
def buffers_worker(rank, world_size, broadcast_buffers):
    torch.manual_seed(0)
    model = TinyBNNet(dtype=torch.float64)
    ddp = MiniDDP(model, broadcast_buffers=broadcast_buffers)
    g = torch.Generator().manual_seed(100 + rank)       # every rank sees different data
    x = torch.randn(8, 8, generator=g, dtype=torch.float64) * (rank + 1)
    ddp(x).sum().backward()                              # train-mode forward updates running stats
    after_train = {n: b.clone() for n, b in model.named_buffers()}
    ddp.eval()
    with torch.no_grad():
        ddp(x)                                           # forward: buffers broadcast from rank 0 first
    after_eval = {n: b.clone() for n, b in model.named_buffers()}
    return dict(after_train=after_train, after_eval=after_eval)


@pytest.mark.parametrize("broadcast_buffers", [True, False])
def test_buffers_are_broadcast_from_rank0(broadcast_buffers):
    results = run_distributed(buffers_worker, WORLD, broadcast_buffers, timeout_s=60, deadline_s=120)
    r0, r1 = results
    # local training-mode forwards made the running statistics diverge
    assert not np.allclose(r0["after_train"]["bn.running_mean"], r1["after_train"]["bn.running_mean"])
    for name in r0["after_eval"]:
        if broadcast_buffers:
            # the next forward first overwrote every rank's buffers with rank 0's values
            np.testing.assert_array_equal(r1["after_eval"][name], r0["after_train"][name])
            np.testing.assert_array_equal(r0["after_eval"][name], r0["after_train"][name])
        elif name != "bn.num_batches_tracked":
            assert not np.allclose(r1["after_eval"][name], r0["after_eval"][name])


# --------------------------------------------------------------------- Fig. 3(a) -----
def order_worker(rank, world_size, unsafe):
    torch.manual_seed(0)
    model = OrderSwapNet(8, dtype=torch.float64)
    ddp = MiniDDP(model, bucket_cap_mb=0.0, _unsafe_ignore_bucket_order=unsafe)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(WORLD * PER_RANK, 8, generator=g, dtype=torch.float64)
    xs = x[rank * PER_RANK:(rank + 1) * PER_RANK]
    # rank 0 runs b(a(x)), rank 1 runs a(b(x)): gradients become ready in opposite orders
    ddp(xs, swap=(rank == 1)).pow(2).mean().backward()
    ready_order = sorted(range(2), key=lambda i: ddp.reducer.ready_times[i])
    return dict(a=model.a.weight.grad.clone(), b=model.b.weight.grad.clone(),
                launch_order=list(ddp.reducer.launch_order), ready_order=ready_order)


def order_reference():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(WORLD * PER_RANK, 8, generator=g, dtype=torch.float64)
    total = {"a": 0, "b": 0}
    for r in range(WORLD):
        torch.manual_seed(0)
        model = OrderSwapNet(8, dtype=torch.float64)
        model(x[r * PER_RANK:(r + 1) * PER_RANK], swap=(r == 1)).pow(2).mean().backward()
        total["a"] = total["a"] + model.a.weight.grad
        total["b"] = total["b"] + model.b.weight.grad
    return {k: (v / WORLD).numpy() for k, v in total.items()}


def test_bucket_order_rule_keeps_replicas_correct():
    results = run_distributed(order_worker, WORLD, False, timeout_s=60, deadline_s=120)
    ref = order_reference()
    # params: a.weight=0, b.weight=1.  Rank 0 finishes b first, rank 1 finishes a first ...
    assert results[0]["ready_order"] == [1, 0]
    assert results[1]["ready_order"] == [0, 1]
    for res in results:
        # ... yet both launch the buckets in the same fixed order (bucket 0 = b.weight).
        assert res["launch_order"] == [0, 1]
        np.testing.assert_allclose(res["a"], ref["a"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(res["b"], ref["b"], rtol=0, atol=1e-12)


def test_ignoring_bucket_order_silently_corrupts_gradients():
    results = run_distributed(order_worker, WORLD, True, timeout_s=60, deadline_s=120)
    ref = order_reference()
    r0, r1 = results
    assert r0["launch_order"] == [0, 1] and r1["launch_order"] == [1, 0]
    # AllReduce paired rank 0's b-gradient with rank 1's a-gradient: same shape, no error,
    # wrong numbers, and the two replicas now disagree.
    assert not np.allclose(r0["b"], ref["b"])
    assert not np.allclose(r0["b"], r1["b"])
    np.testing.assert_allclose(r0["b"], r1["a"], rtol=0, atol=1e-12)
