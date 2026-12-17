"""Example 5: train a small ResNet on MNIST with 2 processes.

Every process holds a full copy of the model and trains on its own half of MNIST.  MiniDDP
averages the gradients at every step, so the two copies stay identical while they learn
from all the data.

What to look for in the output: the loss goes down, the model reads most test digits
correctly, and the parameters of the two processes are still exactly equal at the end.

Run:  uv run python examples/05_train_mnist.py
"""
import torch
import torch.nn.functional as F

from miniddp import MiniDDP, run_distributed
from miniddp.data import load_mnist
from miniddp.models import MnistResNet

STEPS = 300
BATCH = 32          # per process


def worker(rank, world_size):
    x, y = load_mnist(train=True)
    x, y = x[rank::world_size], y[rank::world_size]         # this process's half of the training set
    torch.manual_seed(rank)                                 # every process draws its own batches
    model = MiniDDP(MnistResNet(widths=(8, 16, 32)))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    losses = []
    for _ in range(STEPS):
        idx = torch.randint(len(x), (BATCH,))
        loss = F.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())

    accuracy = None
    if rank == 0:                                           # one process checks the model on the test set
        x_test, y_test = load_mnist(train=False)
        model.eval()
        with torch.no_grad():
            accuracy = (model.module(x_test).argmax(1) == y_test).float().mean().item()
    params = torch.cat([p.detach().flatten() for p in model.parameters()])
    return dict(losses=losses, accuracy=accuracy, params=params)


if __name__ == "__main__":
    r0, r1 = run_distributed(worker, 2, timeout_s=300)
    print(f"2 processes, {BATCH} images each per step")
    for end in range(50, STEPS + 1, 50):
        mean_loss = (sum(r0["losses"][end - 50:end]) + sum(r1["losses"][end - 50:end])) / 100
        print(f"steps {end - 49:3d}-{end:3d}: mean training loss {mean_loss:.3f}")
    print(f"test accuracy after {STEPS} steps: {100 * r0['accuracy']:.1f}%")
    print(f"largest difference between the parameters of the 2 processes: {abs(r0['params'] - r1['params']).max():.3g}")
