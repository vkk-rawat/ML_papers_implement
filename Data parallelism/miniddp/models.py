"""Models used by the tests, examples and experiments.

Toy models (for exact correctness checks and the Fig. 3 pitfalls):

* :class:`ToyMLP`: no BatchNorm or dropout, so DDP is *exactly* equivalent to local training.
* :class:`BranchyNet`: a dynamic model whose ``branch`` layer is sometimes skipped (Fig. 3b).
* :class:`OrderSwapNet`: two same-shaped layers whose execution order can differ (Fig. 3a).
* :class:`TinyBNNet`: has BatchNorm buffers, to test buffer broadcasting (§4.1).

Benchmark models (scaled versions of the paper's §5 workloads):

* ResNet-50 and ResNet-152 from torchvision.  The parameter counts are the paper's;
  only the input resolution is reduced so a CPU can run them.  ResNet-18 is the smaller
  stand-in when two copies of ResNet-50 do not fit in the free memory.
* :class:`BertLike`: a BERT-style Transformer encoder (BERT-base width or narrower, fewer layers).
* :class:`MnistResNet`: a small ResNet for the MNIST convergence experiment (Fig. 11).
"""
from __future__ import annotations

from typing import Callable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- toys --
class ToyMLP(nn.Module):
    def __init__(self, sizes=(16, 32, 32, 32, 4), dtype=torch.float32):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b, dtype=dtype) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return x


class BranchyNet(nn.Module):
    """``branch`` takes part only when ``use_branch=True``, like a skipped layer (Fig. 3b)."""

    def __init__(self, d_in=8, d_hidden=16, d_out=4, dtype=torch.float32):
        super().__init__()
        self.trunk = nn.Linear(d_in, d_hidden, dtype=dtype)
        self.branch = nn.Linear(d_hidden, d_hidden, dtype=dtype)
        self.head = nn.Linear(d_hidden, d_out, dtype=dtype)

    def forward(self, x, use_branch: bool = True):
        h = torch.tanh(self.trunk(x))
        if use_branch:
            h = h + torch.tanh(self.branch(h))
        return self.head(h)


class OrderSwapNet(nn.Module):
    """Two equally shaped layers whose execution order is chosen at run time (Fig. 3a).

    ``swap=False`` computes ``b(a(x))``, so backward produces ``b``'s gradient first.
    ``swap=True`` computes ``a(b(x))``, so ``a``'s gradient is ready first.
    """

    def __init__(self, d=8, dtype=torch.float32):
        super().__init__()
        self.a = nn.Linear(d, d, bias=False, dtype=dtype)
        self.b = nn.Linear(d, d, bias=False, dtype=dtype)

    def forward(self, x, swap: bool = False):
        if swap:
            return self.a(torch.tanh(self.b(x)))
        return self.b(torch.tanh(self.a(x)))


class TinyBNNet(nn.Module):
    """A model with BatchNorm buffers (running mean/var) for §4.1 buffer broadcasting."""

    def __init__(self, d_in=8, d_hidden=16, d_out=4, dtype=torch.float32):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden, dtype=dtype)
        self.bn = nn.BatchNorm1d(d_hidden, dtype=dtype)
        self.fc2 = nn.Linear(d_hidden, d_out, dtype=dtype)

    def forward(self, x):
        return self.fc2(torch.relu(self.bn(self.fc1(x))))


# ------------------------------------------------------------------------ ResNets ----
def resnet18(num_classes: int = 1000) -> nn.Module:
    from torchvision.models import resnet18 as _resnet18

    return _resnet18(weights=None, num_classes=num_classes)


def resnet50(num_classes: int = 1000) -> nn.Module:
    from torchvision.models import resnet50 as _resnet50

    return _resnet50(weights=None, num_classes=num_classes)


def resnet152(num_classes: int = 1000) -> nn.Module:
    from torchvision.models import resnet152 as _resnet152

    return _resnet152(weights=None, num_classes=num_classes)


class _BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class MnistResNet(nn.Module):
    """A CIFAR-style ResNet-20 (3 stages x 3 basic blocks) for 1x28x28 inputs (~0.27M params)."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1, widths=(16, 32, 64), blocks=(3, 3, 3)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, widths[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        layers, c_in = [], widths[0]
        for stage, (w, n) in enumerate(zip(widths, blocks)):
            for b in range(n):
                stride = 2 if (stage > 0 and b == 0) else 1
                layers.append(_BasicBlock(c_in, w, stride))
                c_in = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layers(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# --------------------------------------------------------------------------- BERT ----
class BertLike(nn.Module):
    """A BERT-style encoder for sequence classification.

    The defaults follow BERT-base (hidden 768, 12 heads, FFN 3072, vocabulary 30522),
    but with 6 instead of 12 layers (~67M parameters, ~2.6x ResNet-50) so that several
    replicas fit in this machine's RAM.  Parameter registration order matches the forward
    order (embeddings -> encoder layers -> pooler -> classifier).
    """

    def __init__(self, vocab_size=30522, hidden=768, layers=6, heads=12, ffn=3072, max_len=512,
                 num_classes=2, dropout=0.1):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden)
        self.position_embeddings = nn.Embedding(max_len, hidden)
        self.token_type_embeddings = nn.Embedding(2, hidden)
        self.embedding_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(hidden, heads, ffn, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pooler = nn.Linear(hidden, hidden)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, input_ids):
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        h = self.word_embeddings(input_ids) + self.position_embeddings(positions)
        h = h + self.token_type_embeddings(torch.zeros_like(input_ids))
        h = self.dropout(self.embedding_norm(h))
        h = self.encoder(h)
        pooled = torch.tanh(self.pooler(h[:, 0]))
        return self.classifier(pooled)


# ---------------------------------------------------------------------- registry -----
BatchFn = Callable[[int, torch.Generator], Tuple[torch.Tensor, torch.Tensor]]


def build_benchmark_model(name: str, image_size: int = 64, seq_len: int = 32, bert_layers: int = 6,
                          bert_hidden: int = 768, bert_vocab: int = 30522,
                          num_classes: int = 1000) -> Tuple[nn.Module, BatchFn]:
    """Return ``(model, make_batch)``, where ``make_batch(batch_size, generator)`` gives
    synthetic ``(inputs, labels)``: random data, as in the paper's §5 benchmarks."""
    if name in ("resnet18", "resnet50", "resnet152"):
        model = {"resnet18": resnet18, "resnet50": resnet50, "resnet152": resnet152}[name](num_classes)

        def make_batch(bs: int, g: torch.Generator):
            x = torch.randn(bs, 3, image_size, image_size, generator=g)
            y = torch.randint(0, num_classes, (bs,), generator=g)
            return x, y

        return model, make_batch
    if name == "bert":
        # BERT-base proportions at any width: 64 dimensions per head, FFN 4 times the hidden size.
        model = BertLike(vocab_size=bert_vocab, hidden=bert_hidden, layers=bert_layers, heads=bert_hidden // 64,
                         ffn=4 * bert_hidden)
        vocab = model.word_embeddings.num_embeddings

        def make_batch(bs: int, g: torch.Generator):
            x = torch.randint(0, vocab, (bs, seq_len), generator=g)
            y = torch.randint(0, 2, (bs,), generator=g)
            return x, y

        return model, make_batch
    if name == "mnist_resnet":
        model = MnistResNet()

        def make_batch(bs: int, g: torch.Generator):
            x = torch.randn(bs, 1, 28, 28, generator=g)
            y = torch.randint(0, 10, (bs,), generator=g)
            return x, y

        return model, make_batch
    raise ValueError(f"unknown model {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
