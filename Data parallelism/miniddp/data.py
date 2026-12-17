"""Datasets for the end-to-end example and the convergence experiment (Fig. 11)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

#: ``Data parallelism/data`` (git-ignored).
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def load_mnist(train: bool = True, root: Path = DATA_ROOT, download: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return MNIST as in-memory tensors ``(images [N,1,28,28] float32 normalized, labels int64)``.

    Downloads once into ``root`` (about 11 MB of compressed files).
    """
    from torchvision.datasets import MNIST

    ds = MNIST(str(root), train=train, download=download)
    x = ds.data.unsqueeze(1).float().div_(255.0).sub_(MNIST_MEAN).div_(MNIST_STD)
    y = ds.targets.clone().long()
    return x, y
