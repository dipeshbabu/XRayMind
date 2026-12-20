"""Paired channel interventions for single-use PyTorch modules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PatchResult:
    baseline: Tensor
    patched: Tensor

    @property
    def effect(self) -> Tensor:
        """Signed target logit lost after donor substitution."""
        return self.baseline - self.patched


@torch.no_grad()
def patch_channels(
    model: nn.Module, images: Tensor, donors: Tensor, *,
    layer: str, channels: Sequence[int], target: int, head: str = "classifier",
) -> PatchResult:
    """Swap corresponding rows at a named layer and read a pre-sigmoid head.

    Use an isolated eval model with no concurrent forwards. Inputs must already
    be preprocessed. Layer outputs must be NC or NCHW. Each selected module
    must run exactly once per forward. Results are detached CPU vectors.
    """
    if any(m.training for m in model.modules()):
        raise ValueError("Call model.eval() before patching")
    if (images.shape != donors.shape or images.ndim < 2 or not len(images)
            or images.device != donors.device or images.dtype != donors.dtype):
        raise ValueError("Expected compatible nonempty paired batches")
    ids = tuple(channels)
    if (not ids or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected distinct nonnegative channel indices")
    source, readout = model.get_submodule(layer), model.get_submodule(head)
    if source is readout:
        raise ValueError("Choose a layer upstream of the logit head")

    def run(batch, mode, replacement=None):
        seen = []

        def intervene(module, args, out):
            if seen:
                raise ValueError("Layer must run exactly once before head")
            if (not isinstance(out, Tensor) or out.ndim not in (2, 4)
                    or out.size(0) != len(batch) or max(ids) >= out.size(1)):
                raise ValueError("Expected NC or NCHW output with valid channels")
            selected = out[:, ids]
            seen.append(selected if mode == "capture" else None)
            if mode == "patch":
                if selected.shape != replacement.shape:
                    raise ValueError("Incompatible donor activations")
                changed = out.clone()
                changed[:, ids] = replacement
                return changed

        def read(module, args, out):
            if len(seen) != 1:
                raise ValueError("Head must run once after the layer")
            if (not isinstance(out, Tensor) or out.ndim != 2 or out.size(0) != len(batch)
                    or type(target) is not int or not 0 <= target < out.size(1)):
                raise ValueError("Expected a valid target and batch of logits")
            seen.append(out[:, target].detach().cpu().clone())

        with source.register_forward_hook(intervene), readout.register_forward_hook(read):
            model(batch)
        if len(seen) != 2:
            raise ValueError("Selected layer or head did not execute")
        return seen

    baseline = run(images, "baseline")[1]
    donor = run(donors, "capture")[0]
    patched = run(images, "patch", donor)[1]
    return PatchResult(baseline, patched)
