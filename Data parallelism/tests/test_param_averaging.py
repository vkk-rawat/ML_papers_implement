"""§2.2: gradient synchronization vs parameter averaging.

Claims checked:
* DDP (gradient averaging) matches local training for every optimizer, Adam included.
* Parameter averaging after *every* step also matches for linear optimizers: plain SGD
  and SGD with momentum.  The momentum buffers differ per replica, but their average
  follows the same linear recursion as the global momentum.  The paper glosses over
  this nuance.
* It does *not* match for Adam (non-linear in the gradients) or when averaging only
  every k > 1 steps, which is how parameter averaging is used to save communication.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from miniddp import MiniDDP, ParameterAveraging, run_distributed
from miniddp.models import ToyMLP

WORLD = 2
PER_RANK = 4
STEPS = 6

CASES = [
    # (name, optimizer, averaging period, expected to match local training?)
    ("sgd_every_step", "sgd", 1, True),
    ("momentum_every_step", "momentum", 1, True),
    ("adam_every_step", "adam", 1, False),
    ("sgd_every_2_steps", "sgd", 2, False),
    ("momentum_every_2_steps", "momentum", 2, False),
]


def make_optimizer(kind, params):
    if kind == "sgd":
        return torch.optim.SGD(params, lr=0.1)
    if kind == "momentum":
        return torch.optim.SGD(params, lr=0.1, momentum=0.9)
    return torch.optim.Adam(params, lr=0.01)


def make_model():
    torch.manual_seed(0)
    return ToyMLP((8, 16, 16, 4), dtype=torch.float64)


def batch(step):
    g = torch.Generator().manual_seed(200 + step)
    return (torch.randn(WORLD * PER_RANK, 8, generator=g, dtype=torch.float64),
            torch.randn(WORLD * PER_RANK, 4, generator=g, dtype=torch.float64))


def local_training(kind):
    model = make_model()
    opt = make_optimizer(kind, model.parameters())
    for step in range(STEPS):
        x, y = batch(step)
        F.mse_loss(model(x), y).backward()
        opt.step()
        opt.zero_grad()
    return [p.detach().numpy().copy() for p in model.parameters()]


def averaging_worker(rank, world_size):
    lo, hi = rank * PER_RANK, (rank + 1) * PER_RANK
    out = {}
    for name, kind, period, _ in CASES:
        model = make_model()
        pa = ParameterAveraging(model, make_optimizer(kind, model.parameters()), period=period)
        for step in range(STEPS):
            x, y = batch(step)
            F.mse_loss(pa(x[lo:hi]), y[lo:hi]).backward()
            pa.step()
            pa.zero_grad()
        out[name] = [p.detach().clone() for p in model.parameters()]
    for kind in ("sgd", "momentum", "adam"):
        model = make_model()
        ddp = MiniDDP(model)
        opt = make_optimizer(kind, ddp.parameters())
        for step in range(STEPS):
            x, y = batch(step)
            F.mse_loss(ddp(x[lo:hi]), y[lo:hi]).backward()
            opt.step()
            opt.zero_grad()
        out[f"ddp_{kind}"] = [p.detach().clone() for p in model.parameters()]
    return out


@pytest.fixture(scope="module")
def results():
    return run_distributed(averaging_worker, WORLD, timeout_s=60, deadline_s=180)


def max_diff(a, b):
    return max(float(np.abs(x - y).max()) for x, y in zip(a, b))


@pytest.mark.parametrize("kind", ["sgd", "momentum", "adam"])
def test_ddp_matches_local_training_for_every_optimizer(results, kind):
    ref = local_training(kind)
    for res in results:
        assert max_diff(res[f"ddp_{kind}"], ref) < 1e-10


@pytest.mark.parametrize("name,kind,period,should_match", CASES, ids=[c[0] for c in CASES])
def test_parameter_averaging(results, name, kind, period, should_match):
    ref = local_training(kind)
    diff = max_diff(results[0][name], ref)
    if should_match:
        assert diff < 1e-10, f"{name}: expected a match, max diff {diff:.3e}"
    else:
        assert diff > 1e-6, f"{name}: expected a mismatch, max diff {diff:.3e}"
    # replicas agree with each other right after an averaging step (STEPS % period == 0)
    assert max_diff(results[0][name], results[1][name]) < 1e-12
