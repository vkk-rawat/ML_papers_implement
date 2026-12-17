"""Example 4: skipping synchronization with ``no_sync`` (Section 3.2.4).

This is the paper's ``no_sync`` snippet.  Inside ``with ddp.no_sync():`` the backward pass
does not talk to the other processes: the gradients just add up in ``.grad``.  The first
backward pass outside the block sends everything that has added up.

What to look for in the output:

* the number of AllReduce calls stays 0 inside the block and becomes 1 after it;
* the gradient at the end is the average, over the processes, of the gradients each process
  added up from its own three batches.

Run:  uv run python examples/04_no_sync.py
"""
import copy

import torch
import torch.nn as nn

from miniddp import MiniDDP, run_distributed

loss_fn = nn.MSELoss()


def worker(rank, world_size):
    torch.manual_seed(0)
    net = nn.Linear(10, 10).double()
    local = copy.deepcopy(net)                  # a copy that never talks to anyone, for comparison
    torch.manual_seed(100 + rank)               # every process has its own data
    inputs = torch.randn(3, 20, 10).double()
    expected_outputs = torch.randn(3, 20, 10).double()

    ddp = MiniDDP(net)
    calls = []
    with ddp.no_sync():
        for inp, exp in zip(inputs[:2], expected_outputs[:2]):
            loss_fn(ddp(inp), exp).backward()   # no synchronization, accumulate grads
            calls.append(ddp.reducer.num_allreduce_calls)
    loss_fn(ddp(inputs[2]), expected_outputs[2]).backward()     # synchronize grads
    calls.append(ddp.reducer.num_allreduce_calls)

    for inp, exp in zip(inputs, expected_outputs):
        loss_fn(local(inp), exp).backward()     # what this process adds up on its own
    return dict(calls=calls, grad=net.weight.grad, local_grad=local.weight.grad)


if __name__ == "__main__":
    r0, r1 = run_distributed(worker, 2)
    print(f"AllReduce calls after each of the 3 backward passes: {r0['calls']}")
    average = (r0["local_grad"] + r1["local_grad"]) / 2
    print("Largest difference between the gradient after the last backward pass and")
    print(f"the average of what the 2 processes added up on their own: {abs(r0['grad'] - average).max():.1e}")
    print(f"Largest difference between the gradients of the 2 processes: {abs(r0['grad'] - r1['grad']).max():.1e}")
