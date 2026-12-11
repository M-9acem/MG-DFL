"""CIFAR-10 held in device memory and Dirichlet non-IID partitioning."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import torch


def load_cifar10(data_dir: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_train, y_train, x_test, y_test) on ``device``.

    Images are kept as uint8 NCHW (4x less device memory, so several runs can share
    one GPU); apply :func:`normalize` per batch. No augmentation.
    """
    from torchvision.datasets import CIFAR10

    download = not os.path.isdir(os.path.join(data_dir, "cifar-10-batches-py"))
    tr = CIFAR10(data_dir, train=True, download=download)
    te = CIFAR10(data_dir, train=False, download=download)

    def to_t(ds):
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.as_tensor(ds.targets, dtype=torch.long)
        return x.to(device), y.to(device)

    return (*to_t(tr), *to_t(te))


def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8 -> float, (x / 255 - 0.5) / 0.5."""
    return x.float().div_(127.5).sub_(1.0)


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int,
                        min_size: int = 10) -> List[np.ndarray]:
    """Split sample indices across clients with per-class Dirichlet(alpha) proportions.

    Resamples until every client has at least ``min_size`` samples.
    """
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    for _ in range(1000):
        parts: List[List[int]] = [[] for _ in range(num_clients)]
        for y in range(num_classes):
            idx = np.where(labels == y)[0]
            rng.shuffle(idx)
            p = rng.dirichlet([alpha] * num_clients)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for i, shard in enumerate(np.split(idx, cuts)):
                parts[i].extend(shard.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p), dtype=np.int64) for p in parts]
    raise RuntimeError("Dirichlet partition failed to give every client min_size samples")
