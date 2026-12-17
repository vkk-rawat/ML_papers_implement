"""Mathematical equivalence (§1, §3): DDP on N processes == local training on the N*B batch.

Every configuration (bucket sizes, overlap on/off, round-robin process groups, and the
official torch DDP) must reproduce the local reference: first-step gradients and the
parameters after several SGD-with-momentum steps, in float64.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miniddp import MiniDDP, RoundRobinProcessGroup, run_distributed
from miniddp.models import ToyMLP

STEPS = 4
GLOBAL_BATCH = 16
D_IN, D_OUT = 16, 4
LR, MOMENTUM = 0.1, 0.9

CONFIGS = [
    dict(impl="mini", bucket_cap_mb=0.0, overlap=True),       # one AllReduce per parameter
    dict(impl="mini", bucket_cap_mb=0.002, overlap=True),     # ~2 KB -> several buckets
    dict(impl="mini", bucket_cap_mb=25.0, overlap=True),      # PyTorch default
    dict(impl="mini", bucket_cap_mb=1e6, overlap=True),       # everything in one bucket
    dict(impl="mini", bucket_cap_mb=0.002, overlap=False),    # bucketing, no overlap
    dict(impl="mini", bucket_cap_mb=0.0, overlap=False),      # the naive solution (§3.2.1)
    dict(impl="mini", bucket_cap_mb=0.002, overlap=True, round_robin=3),
    dict(impl="official", bucket_cap_mb=0.002),               # torch.nn.parallel.DistributedDataParallel
]


def make_model():
    torch.manual_seed(0)
    return ToyMLP((D_IN, 32, 32, 32, D_OUT), dtype=torch.float64)


def make_data(step):
    g = torch.Generator().manual_seed(1000 + step)
    x = torch.randn(GLOBAL_BATCH, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(GLOBAL_BATCH, D_OUT, generator=g, dtype=torch.float64)
    return x, y


def local_reference():
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    first_grads = None
    for step in range(STEPS):
        x, y = make_data(step)
        F.mse_loss(model(x), y).backward()
        if step == 0:
            first_grads = [p.grad.clone().numpy() for p in model.parameters()]
        opt.step()
        opt.zero_grad()
    return first_grads, [p.detach().clone().numpy() for p in model.parameters()]


def equivalence_worker(rank, world_size, configs):
    results = []
    for cfg in configs:
        model = make_model()
        if rank != 0:
            # Desynchronize the replicas on purpose: the constructor's broadcast from
            # rank 0 (Alg. 1 lines 2-3) must bring them back to the same state.
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(float(rank))
        if cfg["impl"] == "official":
            ddp = nn.parallel.DistributedDataParallel(model, bucket_cap_mb=cfg["bucket_cap_mb"])
            num_buckets = None
        else:
            pg = RoundRobinProcessGroup(cfg["round_robin"]) if cfg.get("round_robin") else None
            ddp = MiniDDP(model, process_group=pg, bucket_cap_mb=cfg["bucket_cap_mb"], overlap=cfg["overlap"])
            num_buckets = len(ddp.reducer.buckets)
        opt = torch.optim.SGD(ddp.parameters(), lr=LR, momentum=MOMENTUM)
        per_rank = GLOBAL_BATCH // world_size
        lo, hi = rank * per_rank, (rank + 1) * per_rank
        first_grads = None
        for step in range(STEPS):
            x, y = make_data(step)
            F.mse_loss(ddp(x[lo:hi]), y[lo:hi]).backward()
            if step == 0:
                first_grads = [p.grad.clone() for p in model.parameters()]
            opt.step()
            opt.zero_grad()
        results.append(dict(first_grads=first_grads, params=[p.detach().clone() for p in model.parameters()],
                            num_buckets=num_buckets))
    return results


@pytest.fixture(scope="module")
def reference():
    return local_reference()


@pytest.fixture(scope="module", params=[1, 2, 4], ids=lambda w: f"world{w}")
def dist_results(request):
    world = request.param
    return world, run_distributed(equivalence_worker, world, CONFIGS, timeout_s=60, deadline_s=240)


def test_ddp_matches_local_training(dist_results, reference):
    world, results = dist_results
    ref_grads, ref_params = reference
    for rank, per_cfg in enumerate(results):
        for cfg, res in zip(CONFIGS, per_cfg):
            msg = f"world={world} rank={rank} cfg={cfg}"
            for g, rg in zip(res["first_grads"], ref_grads):
                np.testing.assert_allclose(g, rg, rtol=0, atol=1e-12, err_msg=msg)
            for p, rp in zip(res["params"], ref_params):
                np.testing.assert_allclose(p, rp, rtol=0, atol=1e-10, err_msg=msg)


def test_replicas_identical_across_ranks(dist_results):
    world, results = dist_results
    for per_cfg in results[1:]:
        for res, res0 in zip(per_cfg, results[0]):
            for p, p0 in zip(res["params"], res0["params"]):
                np.testing.assert_array_equal(p, p0)


def test_bucket_counts(dist_results):
    _, results = dist_results
    counts = [res["num_buckets"] for res in results[0]]
    n_params = 8  # 4 Linear layers x (weight, bias)
    assert counts[0] == n_params          # 0 MB: one bucket per parameter
    assert 1 < counts[1] < n_params       # small cap: several buckets
    assert counts[3] == 1                 # huge cap: a single bucket
