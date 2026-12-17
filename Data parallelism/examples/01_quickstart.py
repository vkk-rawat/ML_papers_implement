"""Example 1: the paper's code snippet, run on 2 processes (Section 3.1).

The paper's point: turning local training into distributed training takes one new line,
``net = DistributedDataParallel(net)``.  Here MiniDDP stands in for it.

What to look for in the output:

* the two processes start from different weights, and are equal right after ``MiniDDP(net)``:
  the constructor copies process 0's model to everyone (Algorithm 1, lines 2-3);
* the processes see different data, so their losses differ, but after every step their
  parameters are still exactly equal: both applied the same averaged gradient;
* the gradients travel in one bucket, filled in the reverse order of ``net.parameters()``.

Run:  uv run python examples/01_quickstart.py
"""
import torch
import torch.nn as nn
import torch.optim as optim

from miniddp import MiniDDP, run_distributed

STEPS = 5


def flat(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def worker(rank, world_size):
    torch.manual_seed(rank)                     # different weights and different data in every process

    # setup model and optimizer
    net = nn.Linear(10, 10)
    before = flat(net)
    net = MiniDDP(net)                          # the only line that differs from local training
    after = flat(net)
    opt = optim.SGD(net.parameters(), lr=0.01)

    inp = torch.randn(20, 10)
    exp = torch.randn(20, 10)
    losses, params = [], []
    for _ in range(STEPS):
        out = net(inp)                          # run forward pass
        loss = nn.MSELoss()(out, exp)
        loss.backward()                         # run backward pass: MiniDDP averages the gradients here
        opt.step()                              # update parameters
        opt.zero_grad()
        losses.append(loss.item())
        params.append(flat(net))
    return dict(before=before, after=after, losses=losses, params=params, buckets=net.bucket_summary())


def difference(a, b):
    return float(abs(a - b).max())


if __name__ == "__main__":
    r0, r1 = run_distributed(worker, 2)
    print("Largest difference between the parameters of process 0 and process 1")
    print(f"  before MiniDDP(net): {difference(r0['before'], r1['before']):.3g}")
    print(f"  after  MiniDDP(net): {difference(r0['after'], r1['after']):.3g}")
    print()
    print("step   loss on process 0   loss on process 1   largest parameter difference")
    for step in range(STEPS):
        print(f"{step + 1:4d}   {r0['losses'][step]:17.4f}   {r1['losses'][step]:17.4f}   "
              f"{difference(r0['params'][step], r1['params'][step]):28.3g}")
    print()
    print("net.parameters() order: weight, bias")
    for bucket in r0["buckets"]:
        print(f"bucket {bucket['bucket']} (one AllReduce call per step): {', '.join(bucket['params'])}")
