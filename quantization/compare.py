"""Quantize one trained linear layer to INT8 and compare two ways of choosing the scale:
one scale for the whole weight matrix, or one scale per output channel (per row).

    uv run python compare.py

What it does, in under a minute on a laptop CPU:
1. Trains a small network on MNIST (pictures of handwritten digits):  784 pixels -> 128 -> 10 digits.
2. Takes its first linear layer (128 x 784 weights) and stores the weights as int8, in the two ways.
3. Measures what that does to the weights, to the layer's output and to the test accuracy.
4. Repeats step 3 on networks that compute exactly the same, but whose rows differ more and more in size.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from quantizer import dequantize, quantize, weight_qparams

HERE = Path(__file__).resolve().parent
SEED = 0
SCHEMES = {"one scale": False, "one scale per row": True}        # name -> per_channel


def load_mnist():
    """The MNIST digits as flat tensors, pixels scaled to 0..1.  The first run downloads about 12 MB."""
    def tensors(train: bool):
        data = datasets.MNIST(HERE / "data", train=train, download=True)
        return data.data.reshape(-1, 784).float() / 255, data.targets
    return *tensors(True), *tensors(False)


class Net(nn.Module):
    """784 pixels -> 128 hidden units (ReLU) -> 10 digits.  `hidden` is the linear layer we quantize."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.relu(self.hidden(x)))


def train(x, y, epochs: int = 5, batch_size: int = 128) -> Net:
    """Train the network with Adam."""
    torch.manual_seed(SEED)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(batch_size):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def quantized_layer(layer: nn.Linear, per_channel: bool):
    """A copy of the layer whose weights went to int8 and back.  The bias is left as it is.

    Returns (the copy, the int8 weights, their scale or scales).
    """
    weight = layer.weight.detach()
    scale, zero_point = weight_qparams(weight, per_channel)
    q = quantize(weight, scale, zero_point)                     # int8: what gets stored, along with S and Z
    new_layer = copy.deepcopy(layer)
    new_layer.weight.data = dequantize(q, scale, zero_point)    # the real values those integers stand for
    return new_layer, q, scale


@torch.no_grad()
def measure(model: Net, per_channel: bool, x, y, in_use):
    """Quantize the hidden layer of the model and measure what changes.

    in_use marks the rows of the hidden units that switch on for at least one image.  The other units are
    always off: an error in their rows changes an output only if it is large enough to switch them on.
    Returns (a dict of numbers, the weight error of every row).
    """
    layer = model.hidden
    q_layer, q, scale = quantized_layer(layer, per_channel)
    q_model = copy.deepcopy(model)
    q_model.hidden = q_layer
    change = q_layer.weight - layer.weight
    row_error = change.norm(dim=1) / layer.weight.norm(dim=1)   # per row: size of the change / size of the row
    out, q_out = layer(x), q_layer(x)
    pred, q_pred = model(x).argmax(dim=1), q_model(x).argmax(dim=1)
    return {
        "smallest_scale": scale.min().item(),
        "largest_scale": scale.max().item(),
        "weight_error": (change.norm() / layer.weight.norm()).item(),
        "worst_row_error": row_error.max().item(),
        "worst_row_error_in_use": row_error[in_use].max().item(),
        "rows_in_use_rounded_to_zero": (q_layer.weight == 0).all(dim=1)[in_use].sum().item(),
        "output_error": ((q_out - out).norm() / out.norm()).item(),
        "accuracy": (q_pred == y).double().mean().item(),
        "predictions_changed": (q_pred != pred).sum().item(),
        "bytes": q.numel() + 5 * scale.numel(),                 # 1 per weight; 4 per scale and 1 per zero-point
    }, row_error.tolist()


def with_unequal_rows(model: Net, k_max: int) -> Net:
    """The same network, with the rows of its hidden layer made unequal in size.

    Row i of the hidden layer (its weights and its bias) is multiplied by c_i, and column i of the output
    layer is divided by c_i.  Since max(0, c z) = c max(0, z) for c > 0, the network computes exactly what
    it computed before.  c_i = 2^k_i, where k_i is a random whole number from -k_max to k_max: multiplying
    by a power of two is exact in floating point, so not even the last digit of an output changes.
    """
    model = copy.deepcopy(model)
    position = torch.rand(model.hidden.out_features, generator=torch.Generator().manual_seed(SEED)) * 2 - 1
    c = 2.0 ** torch.round(k_max * position)       # `position` is the same for every k_max: only the spread grows
    with torch.no_grad():
        model.hidden.weight.mul_(c[:, None])
        model.hidden.bias.mul_(c)
        model.out.weight.div_(c)
    return model


def row_sizes(model: Net) -> torch.Tensor:
    """The size of every row of the hidden layer: its largest weight minus its smallest."""
    weight = model.hidden.weight.detach()
    return weight.amax(dim=1) - weight.amin(dim=1)


def main() -> None:
    torch.set_num_threads(2)                       # the matrices are small: more threads only add overhead
    x_train, y_train, x_test, y_test = load_mnist()
    start = time.perf_counter()
    model = train(x_train, y_train)
    train_seconds = time.perf_counter() - start
    with torch.no_grad():
        logits = model(x_test)
        # Hidden units that switch on for at least one image.  The others are off for every image we have,
        # so an error in their rows matters only if it is large enough to switch them on.
        in_use = (model.hidden(x_train) > 0).any(dim=0) | (model.hidden(x_test) > 0).any(dim=0)
    accuracy = (logits.argmax(dim=1) == y_test).double().mean().item()
    weight, sizes = model.hidden.weight.detach(), row_sizes(model)
    print(f"trained 784 -> 128 -> 10 on MNIST in {train_seconds:.0f} s: "
          f"{accuracy:.2%} of the {len(y_test):,} test images right")
    print(f"the layer: {weight.shape[0]} x {weight.shape[1]} weights between {weight.min():+.3f} and {weight.max():+.3f}")
    print(f"size of a row (its largest weight minus its smallest): {sizes.min():.3f} to {sizes.max():.3f}, "
          f"median {sizes.median():.3f}")
    print(f"{(~in_use).sum()} of the {len(in_use)} hidden units never switch on, for any training or test image; "
          f"the rows in use have sizes from {sizes[in_use].min():.3f}\n")

    # 1. INT8 on the trained layer: one scale against one scale per row.
    int8, row_error = {}, {}
    for name, per_channel in SCHEMES.items():
        int8[name], row_error[name] = measure(model, per_channel, x_test, y_test, in_use)
    one, per_row = int8["one scale"], int8["one scale per row"]
    table = [
        ("scale (the size of one step)", f"{one['largest_scale']:.5f}",
         f"{per_row['smallest_scale']:.5f} to {per_row['largest_scale']:.5f}"),
        ("weight error", f"{one['weight_error']:.2%}", f"{per_row['weight_error']:.2%}"),
        ("weight error of the worst row", f"{one['worst_row_error']:.2%}", f"{per_row['worst_row_error']:.2%}"),
        ("... of the worst row in use", f"{one['worst_row_error_in_use']:.2%}",
         f"{per_row['worst_row_error_in_use']:.2%}"),
        ("error of the layer's output", f"{one['output_error']:.2%}", f"{per_row['output_error']:.2%}"),
        ("test accuracy", f"{one['accuracy']:.2%}", f"{per_row['accuracy']:.2%}"),
        (f"predictions changed (of {len(y_test):,})", one["predictions_changed"], per_row["predictions_changed"]),
        (f"bytes (float32: {4 * weight.numel():,})", f"{one['bytes']:,}", f"{per_row['bytes']:,}"),
    ]
    print(f"{'INT8':<36}{'one scale':<14}one scale per row")
    for label, a, b in table:
        print(f"{label:<36}{a!s:<14}{b}")

    # 2. The same comparison on networks whose rows differ more and more in size.
    print("\nRows made unequal in size: every row is multiplied by a random power of two between 1/N and N.")
    print("(The row sizes and the rows rounded to 0 are counted over the rows in use.)")
    print(f"{'':<6}{'largest row /':<16}{'one scale:':<12}{'one scale:':<20}one scale per row:")
    print(f"{'N':<6}{'smallest row':<16}{'accuracy':<12}{'rows rounded to 0':<20}accuracy")
    unequal = []
    for k_max in range(7):
        other = with_unequal_rows(model, k_max)
        other_sizes = row_sizes(other)[in_use]
        with torch.no_grad():
            same = torch.equal(other(x_test), logits)
        entry = {"N": 2 ** k_max, "largest_row_over_smallest": (other_sizes.max() / other_sizes.min()).item(),
                 "outputs_identical_before_int8": same}
        for name, per_channel in SCHEMES.items():
            entry[name], _ = measure(other, per_channel, x_test, y_test, in_use)
        unequal.append(entry)
        print(f"{entry['N']:<6}{entry['largest_row_over_smallest']:<16,.1f}{entry['one scale']['accuracy']:<12.2%}"
              f"{entry['one scale']['rows_in_use_rounded_to_zero']:<20}{entry['one scale per row']['accuracy']:.2%}")
    same = all(entry["outputs_identical_before_int8"] for entry in unequal)
    print(f"before INT8, every one of these networks gives exactly the trained network's outputs: {same}")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    metrics = {
        "seed": SEED, "torch": torch.__version__, "train_seconds": round(train_seconds, 1),
        "float_accuracy": accuracy, "test_images": len(y_test),
        "weight_shape": list(weight.shape), "weight_min": weight.min().item(), "weight_max": weight.max().item(),
        "smallest_row": sizes.min().item(), "median_row": sizes.median().item(), "largest_row": sizes.max().item(),
        "units_never_on": int((~in_use).sum()), "smallest_row_in_use": sizes[in_use].min().item(),
        "float32_bytes": 4 * weight.numel(), "int8": int8, "unequal_rows": unequal,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    import plots                                   # imported late: the comparison itself needs no matplotlib
    figures = [plots.plot_rows(sizes.tolist(), row_error, out_dir / "rows.png"),
               plots.plot_unequal_rows(unequal, accuracy, out_dir / "unequal_rows.png")]
    print(f"\nsaved metrics.json, {' and '.join(f.name for f in figures)} in {out_dir}")


if __name__ == "__main__":
    main()
