"""Isolated TorchXRayVision DenseNet inspection and paired interventions."""
from __future__ import annotations

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from .mechanistic import PatchResult, patch_channels


CHECKPOINT = "densenet121-res224-all"
LAYERS = (
    "features.denseblock1", "features.transition1",
    "features.denseblock2", "features.transition2",
    "features.denseblock3", "features.transition3",
    "features.denseblock4", "features.norm5", "classifier",
)


@dataclass(frozen=True)
class Inspection:
    shapes: dict[str, tuple[int, ...]]
    calls: dict[str, int]
    logits: Tensor
    predictions: Tensor


class DenseNetAdapter:
    """Own a dedicated evaluation model. Never share it across forwards."""

    def __init__(self, model: nn.Module):
        if any(module.training for module in model.modules()):
            raise ValueError("Expected an isolated model in eval mode")
        self.model = model
        self.labels = tuple(model.pathologies)
        self.layers = {name: model.get_submodule(name) for name in LAYERS}
        if len(set(self.layers.values())) != len(LAYERS):
            raise ValueError("Aliased layer targets are unsupported")
        if not isinstance(model.classifier, nn.Linear):
            raise ValueError("Expected a linear logit head")

    @classmethod
    def load(cls) -> DenseNetAdapter:
        """Opt in to loading weights, bypassing the inference model cache."""
        import torchxrayvision as xrv

        return cls(xrv.models.get_model(CHECKPOINT).eval().requires_grad_(False))

    def target(self, pathology: str) -> int:
        if not pathology or self.labels.count(pathology) != 1:
            raise ValueError(f"Unknown or ambiguous pathology {pathology!r}")
        return self.labels.index(pathology)

    @torch.no_grad()
    def inspect(self, images: Tensor, *, atol: float = 1e-6, rtol: float = 1e-5) -> Inspection:
        """Record one forward, then replay the linear head outside the hooks."""
        if any(m.training for m in self.model.modules()):
            raise ValueError("Model must stay in eval mode")
        shapes, calls = {}, dict.fromkeys(LAYERS, 0)
        head = {}

        def capture(name):
            def hook(module, args, out):
                calls[name] += 1
                if calls[name] != 1:
                    raise ValueError(f"Reused target {name}")
                if not isinstance(out, Tensor) or out.ndim < 2 or len(out) != len(images):
                    raise ValueError(f"Invalid batch at {name}")
                shapes[name] = tuple(out.shape)
                if name == "classifier":
                    head["input"] = args[0].clone()
                    head["output"] = out.clone()
            return hook

        with ExitStack() as stack:
            for name, module in self.layers.items():
                stack.enter_context(module.register_forward_hook(capture(name)))
            predictions = self.model(images)

        missing = [name for name, count in calls.items() if not count]
        if missing:
            raise ValueError(f"Unused targets {missing}")
        logits = head["output"]
        if logits.shape != (len(images), len(self.labels)) or not torch.isfinite(logits).all():
            raise ValueError("Invalid logits or pathology count")
        direct = self.model.classifier(head["input"])
        torch.testing.assert_close(logits, direct, atol=atol, rtol=rtol)
        return Inspection(shapes, calls, logits.cpu(), predictions.detach().cpu().clone())

    def patch(self, images: Tensor, donors: Tensor, *, pathology: str,
              layer: str, channels: Sequence[int]) -> PatchResult:
        if layer not in LAYERS[:-1]:
            raise ValueError(f"Unknown or non-intervenable layer {layer!r}")
        return patch_channels(self.model, images, donors, layer=layer,
                              channels=channels, target=self.target(pathology))

    def provenance(self) -> dict:
        """Fingerprint the file actually selected by the XRV loader."""
        path = Path(self.model.weights_filename_local)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return {
            "checkpoint": self.model.weights,
            "sha256": digest.hexdigest(),
            "versions": {pkg: version(pkg) for pkg in ("torch", "torchvision", "torchxrayvision")},
        }
