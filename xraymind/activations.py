"""Ordered, resumable activation export for a dedicated DenseNetAdapter."""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import Tensor

from .densenet_adapter import DenseNetAdapter


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _add_tensor(digest, tensor):
    data = tensor.detach().cpu().contiguous()
    digest.update(str((list(data.shape), data.dtype)).encode())
    digest.update(data.reshape(-1).view(torch.uint8).numpy())


def _checkpoint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        _add_tensor(digest, tensor)
    return digest.hexdigest()


def _manifest_digest(manifest):
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("manifest_sha256") != _manifest_digest(manifest):
        raise ValueError("Missing or corrupt activation manifest")
    return manifest


def _commit(path, manifest):
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True)
    temp.replace(path)


def _resume(path, config):
    manifest = _read_manifest(path)
    if manifest.get("config") != config or type(manifest.get("complete")) is not bool:
        raise ValueError("Incompatible extraction configuration")
    expected = {path.name}
    for index, item in enumerate(manifest["shards"]):
        name = f"part-{index:06d}.pt"
        shard = path.parent / name
        if (item["file"] != name or not shard.is_file()
                or _hash_file(shard) != item["sha256"]):
            raise ValueError("Missing or corrupt activation shard")
        expected.add(name)
    if expected != {p.name for p in path.parent.iterdir()}:
        raise ValueError("Uncommitted files in extraction directory")
    return manifest


@torch.no_grad()
def _capture(adapter, images, layers, mode, batch_size):
    """Copy outputs before subsequent in-place operations can change them."""
    captured, result = {}, {}

    def hook(name):
        def collect(module, args, out):
            if name in captured:
                raise ValueError(f"Repeated layer {name}")
            if not isinstance(out, Tensor) or out.ndim not in (2, 4) or len(out) != len(batch):
                raise ValueError(f"Expected NC or NCHW at {name}")
            if mode == "pooled" and out.ndim == 4:
                out = out.mean(dim=(2, 3))
            captured[name] = out.detach().to(device="cpu", copy=True)
        return collect

    with ExitStack() as stack:
        for name in layers:
            stack.enter_context(adapter.layers[name].register_forward_hook(hook(name)))
        for start in range(0, len(images), batch_size):
            batch = torch.stack(images[start:start + batch_size])
            captured.clear()
            adapter.model(batch)
            for name in layers:
                if name not in captured:
                    raise ValueError(f"Missing layer {name}")
                value = captured[name]
                if start == 0:
                    result[name] = value.new_empty((len(images), *value.shape[1:]))
                dest = result[name][start:start + len(batch)]
                if dest.shape != value.shape or dest.dtype != value.dtype:
                    raise ValueError("Inconsistent activation schema")
                dest.copy_(value)
    return result


def export_activations(
    adapter: DenseNetAdapter, samples: Iterable[tuple[str, Tensor]], destination: str | Path,
    *, layers: Sequence[str], preprocessing: str, mode: str = "pooled",
    batch_size: int = 8, shard_size: int = 128, resume: bool = False,
) -> Path:
    """Stream (opaque 64-hex key, CHW tensor) pairs. Resume replays from row zero."""
    layers = list(layers)
    if not layers or len(set(layers)) != len(layers) or not set(layers) <= adapter.layers.keys():
        raise ValueError("Select distinct known layers")
    if mode not in ("pooled", "spatial") or not preprocessing.strip():
        raise ValueError("Invalid mode or empty preprocessing description")
    if any(type(n) is not int or n < 1 for n in (batch_size, shard_size)):
        raise ValueError("Batch and shard sizes must be positive integers")
    if any(m.training for m in adapter.model.modules()):
        raise ValueError("Expected an evaluation model")

    config = dict(version=1, layers=layers, mode=mode, shard_size=shard_size,
                  batch_size=batch_size, checkpoint_sha256=_checkpoint(adapter.model),
                  preprocessing_sha256=hashlib.sha256(preprocessing.encode()).hexdigest())
    path = Path(destination) / "manifest.json"
    if resume:
        manifest = _resume(path, config)
    else:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
        manifest = dict(config=config, complete=False, shards=[])
        _commit(path, manifest)

    items = iter(samples)
    seen = set()
    index = 0
    shards = manifest["shards"]
    while True:
        images, keys = [], []
        digest = hashlib.sha256()
        for key, image in islice(items, shard_size):
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) or key in seen:
                raise ValueError("Expected unique opaque keys, each 64 lowercase hex characters")
            if not isinstance(image, Tensor) or image.ndim != 3:
                raise ValueError("Expected preprocessed CHW tensors")
            seen.add(key)
            keys.append(key)
            images.append(image.detach().clone())
            _add_tensor(digest, images[-1])
        if not keys:
            break
        identity = dict(keys=keys, input_sha256=digest.hexdigest(), offset=len(seen) - len(keys))
        if index < len(shards):
            if any(shards[index].get(k) != v for k, v in identity.items()):
                raise ValueError("Resume input order or content changed")
        else:
            if manifest["complete"]:
                raise ValueError("Cannot append to a completed export")
            features = _capture(adapter, images, layers, mode, batch_size)
            schema = {name: dict(shape=list(t.shape), dtype=str(t.dtype))
                      for name, t in features.items()}
            if shards:
                for name, spec in schema.items():
                    first = shards[0]["tensors"][name]
                    if spec["shape"][1:] != first["shape"][1:] or spec["dtype"] != first["dtype"]:
                        raise ValueError("Activation schema changed between shards")
            shard = path.parent / f"part-{index:06d}.pt"
            temp = shard.with_suffix(".tmp")
            with temp.open("xb") as stream:
                torch.save(features, stream)
            del features
            temp.replace(shard)
            shards.append(dict(**identity, file=shard.name, sha256=_hash_file(shard),
                               tensors=schema))
            _commit(path, manifest)
        index += 1
    if not index or index != len(shards):
        raise ValueError("Empty or shortened sample stream")
    if not manifest["complete"]:
        manifest["complete"] = True
        _commit(path, manifest)
    return path
