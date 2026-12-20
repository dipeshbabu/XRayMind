"""Offline planted shortcut and null controls. No weights or downloads."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from xraymind.sparse import Batch
from xraymind.sparse_study import Labels, study


def fixture():
    labels, batches = {}, []
    rng = torch.Generator().manual_seed(123)
    for split, n in (("development", 64), ("calibration", 32), ("test", 40)):
        keys = tuple(f"private-{split}-{i}" for i in range(n))
        x = torch.randn(n, 4, 3, 3, generator=rng) * 0.05
        for i, key in enumerate(keys):
            disease, tube = i % 2, (i // 2) % 2
            mask = np.zeros((3, 3), dtype=bool)
            mask[1, 2] = True
            x[i, 0] += 2 * disease - 1
            x[i, 1, 1, 2] += 3 * tube
            labels[key] = Labels(disease, tube, mask if tube else None)
        batches.append(Batch(x, keys, keys, split, "block", "toy-v1", "identity-v1"))
    return (*batches, labels)


def head(x):
    return x[:, 0].mean((1, 2)) + 6 * x[:, 1].mean((1, 2))


def demo():
    return study(*fixture(), head)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = demo()
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False)
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
