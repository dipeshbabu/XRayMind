"""CPU TopK dictionaries and matched PCA on frozen NC or NCHW features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .activations import _read_manifest
from .probes import _batches


@dataclass(frozen=True)
class Config:
    layer: str
    width: int = 32
    k: int = 4
    steps: int = 200
    batch_size: int = 64
    seed: int = 7

    def __post_init__(self):
        if not self.layer.strip() or any(
            type(i) is not int or i < 1 for i in (self.width, self.k, self.steps, self.batch_size)
        ):
            raise ValueError("Expected a layer and positive integer sizes")
        if self.k > self.width or type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid sparsity or seed")


@dataclass(frozen=True)
class Batch:
    values: Tensor
    keys: tuple[str, ...]
    patients: tuple[str, ...]
    split: str
    layer: str
    checkpoint: str
    preprocessing: str

    def __post_init__(self):
        x = self.values
        if (
            x.ndim not in (2, 4)
            or not x.numel()
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
            or x.device.type != "cpu"
        ):
            raise ValueError("Expected nonempty finite floating CPU activations")
        if (
            self.split not in ("development", "calibration", "test")
            or len(self.keys) != len(x)
            or len(self.patients) != len(x)
            or len(set(self.keys)) != len(x)
            or any(
                not isinstance(v, str) or not v or v.strip() != v
                for v in (
                    *self.keys,
                    *self.patients,
                    self.layer,
                    self.checkpoint,
                    self.preprocessing,
                )
            )
        ):
            raise ValueError("Invalid split, identity or provenance")

    @property
    def signature(self):
        return self.layer, self.checkpoint, self.preprocessing, tuple(self.values.shape[1:])


def load_split(path, layer, split, membership):
    """membership maps each opaque export key to (patient, split)."""
    path = Path(path)
    manifest = _read_manifest(path)
    cfg = manifest["config"]
    if not manifest["complete"] or cfg["version"] != 1 or layer not in cfg["layers"]:
        raise ValueError("Expected complete v1 activations for the selected layer")
    keys, patients, parts = [], [], []
    seen, owners = set(), {}
    for names, tensors in _batches(path, manifest):
        keep = []
        for i, key in enumerate(names):
            if key in seen or key not in membership:
                raise ValueError("Duplicate or missing sample identity")
            seen.add(key)
            patient, partition = membership[key]
            if owners.setdefault(patient, partition) != partition:
                raise ValueError("Patient overlap")
            if partition == split:
                keep.append(i)
                keys.append(key)
                patients.append(patient)
        if keep:
            parts.append(tensors[layer][keep].float())
    if not parts:
        raise ValueError("Empty split")
    return Batch(
        torch.cat(parts),
        tuple(keys),
        tuple(patients),
        split,
        layer,
        cfg["checkpoint_sha256"],
        cfg["preprocessing_sha256"],
    )


def check_splits(dev, test, calibration=None):
    rows = [(dev, "development"), (test, "test")]
    if calibration is not None:
        rows.append((calibration, "calibration"))
    patients, keys = set(), set()
    for batch, expected in rows:
        if batch.split != expected or batch.signature != dev.signature:
            raise ValueError("Incompatible split or activation provenance")
        if patients.intersection(batch.patients) or keys.intersection(batch.keys):
            raise ValueError("Patient or sample overlap")
        patients.update(batch.patients)
        keys.update(batch.keys)


def _topk(x, encoder, k):
    scores = x @ encoder.T
    ids = scores.abs().topk(k, dim=-1).indices
    return torch.zeros_like(scores).scatter_(-1, ids, scores.gather(-1, ids))


@dataclass(frozen=True)
class Dictionary:
    config: Config
    signature: tuple
    mean: Tensor
    scale: Tensor
    encoder: Tensor
    decoder: Tensor
    pca: Tensor

    def basis(self, method):
        if method == "sparse":
            return self.decoder
        if method == "pca":
            return self.pca
        if method == "channels":
            return torch.eye(len(self.mean))
        raise ValueError("Unknown dictionary method")

    def encode(self, values, method="sparse"):
        if tuple(values.shape[1:]) != self.signature[-1]:
            raise ValueError("Incompatible activation shape")
        z = (values.detach().float().movedim(1, -1) - self.mean) / self.scale
        if method == "sparse":
            return _topk(z, self.encoder, self.config.k)
        return z @ self.basis(method).T

    def decode(self, code, method="sparse"):
        return ((code @ self.basis(method)) * self.scale + self.mean).movedim(-1, 1)

    def save(self, path):
        with Path(path).open("xb") as stream:
            torch.save(dict(version=1, **asdict(self)), stream)

    @classmethod
    def load(cls, path, expected: Batch):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.pop("version", None) != 1 or data.get("signature") != expected.signature:
            raise ValueError("Incompatible dictionary version, layer or checkpoint")
        cfg = data["config"] = Config(**data["config"])
        c = expected.values.size(1)
        shapes = {
            "mean": (c,),
            "scale": (c,),
            "encoder": (cfg.width, c),
            "decoder": (cfg.width, c),
            "pca": (cfg.k, c),
        }
        if (
            cfg.layer != expected.layer
            or any(
                data[k].shape != shape or not torch.isfinite(data[k]).all()
                for k, shape in shapes.items()
            )
            or (data["scale"] <= 0).any()
        ):
            raise ValueError("Invalid dictionary parameters")
        return cls(**data)


def fit(dev: Batch, config: Config) -> Dictionary:
    if dev.split != "development" or dev.layer != config.layer:
        raise ValueError("Fit requires development activations at the configured layer")
    x = dev.values.detach().float().movedim(1, -1).reshape(-1, dev.values.size(1))
    if config.k > min(x.size(0) - 1, x.size(1)):
        raise ValueError("Insufficient data or channels for matched PCA")
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    pca = torch.linalg.svd(z, full_matrices=False).Vh[: config.k].clone()
    rng = torch.Generator().manual_seed(config.seed)
    initial = F.normalize(torch.randn(config.width, x.size(1), generator=rng), dim=1)
    encoder = initial.clone().requires_grad_()
    decoder = initial.requires_grad_()
    optimizer = torch.optim.Adam([encoder, decoder], lr=0.01)
    for _ in range(config.steps):
        sample = z[torch.randint(len(z), (config.batch_size,), generator=rng)]
        loss = F.mse_loss(_topk(sample, encoder, config.k) @ decoder, sample)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            decoder.copy_(F.normalize(decoder, dim=1))
    return Dictionary(config, dev.signature, mean, scale, encoder.detach(), decoder.detach(), pca)


@torch.no_grad()
def logits(head, x):
    out = head(x.clone())
    if not isinstance(out, Tensor) or out.shape != (len(x),) or not torch.isfinite(out).all():
        raise ValueError("Expected one finite frozen target logit per sample")
    return out.detach().cpu().clone()


@torch.no_grad()
def evaluate(model, test, head):
    if test.split != "test" or model.signature != test.signature:
        raise ValueError("Incompatible evaluation split or layer")
    x = test.values.float()
    original = logits(head, x)
    variance = (x - x.mean(dim=0)).square().mean().item()
    results = {}
    for method in ("sparse", "pca"):
        code = model.encode(x, method)
        active = code.reshape(len(x), -1, code.size(-1)).ne(0).any(dim=1)
        reconstructed = model.decode(code, method)
        mse = (x - reconstructed).square().mean().item()
        drift = logits(head, reconstructed) - original
        results[method] = {
            "mse": mse,
            "explained_variance": 1 - mse / variance if variance else None,
            "active_per_sample": active.sum(1).float().mean().item(),
            "dead_fraction": (~active.any(0)).float().mean().item(),
            "logit_mae": drift.abs().mean().item(),
            "signed_drift": drift.mean().item(),
        }
    return results


def benchmark(dev, test, head, configs):
    check_splits(dev, test)
    configs = tuple(configs)
    if len(configs) < 3 or len({c.seed for c in configs}) != len(configs):
        raise ValueError("Declare at least three distinct seeds")
    return [dict(config=asdict(c), **evaluate(fit(dev, c), test, head)) for c in configs]
