"""Example 3: the two traps of Fig. 3 in the paper (Section 3.2.3).

(a) AllReduce pairs calls by position: the first call on one process is added to the first
    call on the other.  Here process 0 runs b(a(x)) and process 1 runs a(b(x)), so their
    gradients become ready in opposite orders.  If each process sends a gradient as soon as it
    is ready, the gradient of ``a`` is added to the gradient of ``b``: wrong numbers, and no
    error.  DDP therefore sends its buckets in one fixed order on every process.

(b) A layer that is skipped gets no gradient, so its bucket never fills up and DDP would wait
    for it forever.  With ``find_unused_parameters=True`` DDP looks at the graph after the
    forward pass and does not wait for parameters that were not used.

Run:  uv run python examples/03_pitfalls.py
"""
import torch

from miniddp import MiniDDP, run_distributed
from miniddp.models import BranchyNet, OrderSwapNet


def order_loss(net, rank):
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(rank))
    return net(x, swap=(rank == 1)).pow(2).mean()


def order_worker(rank, world_size, send_when_ready):
    torch.manual_seed(0)
    # bucket_cap_mb=0: every parameter is a bucket of its own
    net = MiniDDP(OrderSwapNet(8), bucket_cap_mb=0, _unsafe_ignore_bucket_order=send_when_ready)
    order_loss(net, rank).backward()
    buckets = net.bucket_summary()
    sent = [buckets[i]["params"][0] for i in net.reducer.launch_order]
    return dict(sent=sent, grad_a=net.module.a.weight.grad)


def unused_worker(rank, world_size, find_unused_parameters):
    torch.manual_seed(0)
    net = MiniDDP(BranchyNet(), find_unused_parameters=find_unused_parameters)
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(rank))
    try:
        net(x, use_branch=False).pow(2).mean().backward()       # the layer "branch" is skipped
    except RuntimeError as error:
        return "error: " + str(error).split("  In real DDP")[0]
    grads = {name: "no gradient" if p.grad is None else "has a gradient" for name, p in net.module.named_parameters()}
    return f"works: branch.weight {grads['branch.weight']}, head.weight {grads['head.weight']}"


if __name__ == "__main__":
    # The correct gradient of layer a: the average of what the two processes compute on their own.
    correct = 0
    for rank in range(2):
        torch.manual_seed(0)
        net = OrderSwapNet(8)
        order_loss(net, rank).backward()
        correct = correct + net.a.weight.grad / 2

    print("(a) Process 0 runs b(a(x)), process 1 runs a(b(x)).")
    for label, send_when_ready in [("send each gradient as soon as it is ready", True),
                                   ("send in the same fixed order everywhere (DDP)", False)]:
        r0, r1 = run_distributed(order_worker, 2, send_when_ready)
        error = float(abs(torch.as_tensor(r0["grad_a"]) - correct).max())
        print(f"    {label}")
        print(f"        process 0 sends {', '.join(r0['sent'])};  process 1 sends {', '.join(r1['sent'])}")
        print(f"        error in the gradient of a.weight: {error:.1e}")

    print()
    print("(b) Both processes skip the layer 'branch'.")
    for flag in (False, True):
        print(f"    find_unused_parameters={flag}")
        print(f"        {run_distributed(unused_worker, 2, flag)[0]}")
