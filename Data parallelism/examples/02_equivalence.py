"""Example 2: two processes train exactly like one (Sections 1 and 2.2).

The paper's first requirement is mathematical equivalence: N processes with B samples each
must end with the same model as one process that sees all N*B samples.  This example checks
it against one process that trains on 16 samples per step:

* 2 processes with 8 samples each, with MiniDDP and with PyTorch's own DDP: the same model;
* 2 processes that instead average their *parameters* after every step (Section 2.2): the
  same model with plain SGD, but a different one with Adam.

Averaging gradients is exact for every optimizer.  That is why DDP is built on it.

Run:  uv run python examples/02_equivalence.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from miniddp import MiniDDP, ParameterAveraging, run_distributed
from miniddp.models import ToyMLP

STEPS = 5
CASES = [("MiniDDP", "SGD"), ("PyTorch DDP", "SGD"), ("parameter averaging", "SGD"),
         ("MiniDDP", "Adam"), ("PyTorch DDP", "Adam"), ("parameter averaging", "Adam")]


def batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(16, 16, generator=g, dtype=torch.float64), torch.randn(16, 4, generator=g, dtype=torch.float64)


def train(method, optimizer, rows):
    """Train on ``rows`` of every batch and return the final parameters as one vector."""
    torch.manual_seed(0)
    model = ToyMLP((16, 32, 4), dtype=torch.float64)
    net = model
    if method == "MiniDDP":
        net = MiniDDP(model)
    if method == "PyTorch DDP":
        net = nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.SGD(net.parameters(), lr=0.1) if optimizer == "SGD" else torch.optim.Adam(net.parameters(), lr=0.01)
    if method == "parameter averaging":
        opt = ParameterAveraging(model, opt)    # its step(): the local optimizer step, then average the parameters
    for step in range(STEPS):
        x, y = batch(step)
        F.mse_loss(net(x[rows]), y[rows]).backward()
        opt.step()
        opt.zero_grad()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def worker(rank, world_size):
    rows = slice(8 * rank, 8 * rank + 8)        # this process's half of every batch
    return [train(method, optimizer, rows) for method, optimizer in CASES]


if __name__ == "__main__":
    results = run_distributed(worker, 2)[0]     # process 0's models (process 1 holds the same ones)
    print("2 processes with 8 samples each, against 1 process with all 16 samples")
    print()
    print(f"{'method':<21}{'optimizer':<11}largest parameter difference")
    for (method, optimizer), params in zip(CASES, results):
        one_process = train("one process", optimizer, slice(0, 16)).numpy()
        print(f"{method:<21}{optimizer:<11}{abs(params - one_process).max():.1e}")
