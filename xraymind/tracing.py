"""Controlled, retrospective channel interventions on isolated DenseNet models."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import fmean, pstdev
from typing import Mapping, Sequence

import torch
from torch import Tensor

from .densenet_adapter import DenseNetAdapter


def _forward(adapter, batch, layer, target, edit=None):
    """Return raw logits and a copy of the layer output before downstream mutation."""
    observed = {}

    def intervene(module, args, out):
        if observed:
            raise ValueError("Layer must run once before the head")
        if not isinstance(out, Tensor) or out.ndim not in (2, 4) or len(out) != len(batch):
            raise ValueError("Expected NC or NCHW activations")
        value = out.clone()
        if edit is not None:
            edit(value)
        observed["activation"] = value.clone()
        return value

    def read(module, args, out):
        if set(observed) != {"activation"}:
            raise ValueError("Head must run once after the layer")
        if not isinstance(out, Tensor) or out.shape != (len(batch), len(adapter.labels)):
            raise ValueError("Invalid classifier output")
        logits = out[:, target].cpu().clone()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite target logits")
        observed["logits"] = logits

    with (adapter.layers[layer].register_forward_hook(intervene),
          adapter.model.classifier.register_forward_hook(read)):
        adapter.model(batch)
    if "logits" not in observed:
        raise ValueError("Classifier did not run")
    return observed["logits"], observed["activation"]


def _summarize(records):
    # First average within a query. Repeated draws are not independent patients.
    buckets = defaultdict(lambda: defaultdict(list))
    for row in records:
        key = row["layer"], row["group"], row["arm"], row["control"]
        buckets[key][row["query"]].append(row)

    report = []
    for (layer, group, arm, control), queries in buckets.items():
        means, donor_sd, seed_sd = [], [], []
        for rows in queries.values():
            by_seed, by_draw = defaultdict(list), defaultdict(list)
            for row in rows:
                by_seed[row["seed"]].append(row["effect"])
                by_draw[row["draw"]].append(row["effect"])
            means.append(fmean(row["effect"] for row in rows))
            if len(by_draw) > 1:
                donor_sd.extend(pstdev(v) for v in by_seed.values())
            if len(by_seed) > 1:
                seed_sd.extend(pstdev(v) for v in by_draw.values())
        report.append(dict(
            layer=layer, group=group, arm=arm, control=control, queries=len(queries),
            observations=sum(map(len, queries.values())), mean_effect=fmean(means),
            mean_donor_sd=fmean(donor_sd) if donor_sd else None,
            mean_seed_sd=fmean(seed_sd) if seed_sd else None,
        ))
    random_means = {
        (r["layer"], r["group"], r["arm"]): r["mean_effect"]
        for r in report if r["control"] == "random"
    }
    for r in report:
        if r["control"] == "selected":
            key = r["layer"], r["group"], r["arm"]
            r["selected_minus_random"] = r["mean_effect"] - random_means[key]
    return report


def _measure(run, images, original, baseline, ids, replacement, atol, rtol):
    """Replay the actual edited activation with the saved channels restored."""
    def change(out):
        if out.shape != original.shape or replacement.shape != out.shape:
            raise ValueError("Incompatible activation shapes")
        out[:, ids] = replacement[:, ids]

    logits, edited = run(images, change)

    def restore(out):
        out.copy_(edited)
        out[:, ids] = original[:, ids]

    restored, _ = run(images, restore)
    torch.testing.assert_close(restored, baseline, atol=atol, rtol=rtol)
    return baseline - logits, baseline - restored


@torch.no_grad()
def trace_layers(
    adapter: DenseNetAdapter, images: Tensor, *, channels: Mapping[str, Sequence[int]],
    opposite: Sequence[Tensor], same: Sequence[Tensor], groups: Sequence[str],
    seeds: Sequence[int] = (0, 1), pathology: str = "Pneumothorax",
    atol: float = 1e-6, rtol: float = 1e-5,
) -> dict:
    """Compare selected channels with equal-size disjoint random controls.

    Each donor draw is a full batch aligned to the queries. Use group labels
    without identifiers. Run on a dedicated model without concurrent forwards.
    """
    if any(m.training for m in adapter.model.modules()):
        raise ValueError("Expected an evaluation model")
    if not channels or not set(channels) <= (set(adapter.layers) - {"classifier"}):
        raise ValueError("Choose known upstream layers")
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct integer seeds")
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("Invalid tolerance")
    if (images.ndim < 2 or not len(images) or len(groups) != len(images)
            or isinstance(groups, str) or not all(isinstance(g, str) and g for g in groups)):
        raise ValueError("Expected one group label per query")
    if not len(opposite) or not len(same):
        raise ValueError("Both same and opposite donor arms are required")
    for batch in (*opposite, *same):
        if (batch.shape != images.shape or batch.dtype != images.dtype
                or batch.device != images.device):
            raise ValueError("Donor batches must align with queries")

    target = adapter.target(pathology)
    records, passes = [], 0
    for layer, selected in channels.items():
        def run(batch, edit=None):
            nonlocal passes
            passes += 1
            return _forward(adapter, batch, layer, target, edit)

        baseline, original = run(images)
        ids = tuple(selected)
        width = original.shape[1]
        if (not ids or any(type(i) is not int or not 0 <= i < width for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Choose distinct valid channels")
        pool = sorted(set(range(width)) - set(ids))
        if len(pool) < len(ids):
            raise ValueError("Too few channels for a disjoint equal-size control")
        sets = [(None, ids)] + [
            (seed, tuple(random.Random(seed).sample(pool, len(ids)))) for seed in seeds
        ]
        arms = [("self", (images,)), ("ablation", (None,)),
                ("same", same), ("opposite", opposite)]
        for arm, donors in arms:
            for draw, donor in enumerate(donors):
                replacement = torch.zeros_like(original) if donor is None else run(donor)[1]
                for seed, subset in sets:
                    effect, residual = _measure(
                        run, images, original, baseline, subset, replacement, atol, rtol
                    )
                    if arm == "self":
                        torch.testing.assert_close(baseline - effect, baseline, atol=atol, rtol=rtol)
                    for i, group in enumerate(groups):
                        records.append(dict(
                            layer=layer, arm=arm, draw=draw, group=group, query=i,
                            control="selected" if seed is None else "random",
                            seed=seed, channels=list(subset), baseline=baseline[i].item(),
                            effect=effect[i].item(), restoration_error=residual[i].item(),
                        ))

    return dict(pathology=pathology, atol=atol, rtol=rtol, forwards_per_example=passes,
                records=records, summary=_summarize(records))
