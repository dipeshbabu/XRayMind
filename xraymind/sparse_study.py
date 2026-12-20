"""Development-only feature selection and residual-preserving interventions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import fmean, pstdev

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .failure import _score, _train
from .probes import align_mask
from .risk_benchmark import benchmark
from .sparse import Config, check_splits, fit, logits


@dataclass(frozen=True)
class Labels:
    disease: int
    tube: int
    mask: np.ndarray | None = None


def _labels(batch, annotations):
    rows = [annotations[key] for key in batch.keys]
    if any(r.disease not in (0, 1) or r.tube not in (0, 1) for r in rows):
        raise ValueError("Binary disease and tube labels required")
    return rows


def _localize(code, rows, feature, sign):
    hits = eligible = 0
    if code.ndim == 4:
        for maps, row in zip(code, rows):
            if row.tube and row.mask is not None:
                mask = align_mask(row.mask, maps.shape[:2])
                evidence = maps[..., feature] * sign
                if mask.any() and evidence.max() != evidence.min():
                    eligible += 1
                    hits += int(mask.flat[int(evidence.argmax())])
    return {"hits": hits, "eligible": eligible, "hit_rate": hits / eligible if eligible else None}


def _selection(code, rows, budget, seed):
    features = code.reshape(len(rows), -1, code.size(-1)).mean(1).numpy()
    x = StandardScaler().fit_transform(features)
    labels = np.array([r.tube for r in rows], dtype=int)
    if np.unique(labels).size != 2:
        raise ValueError("Both development tube classes required")
    if 2 * budget > x.shape[1]:
        raise ValueError("Insufficient coordinates for disjoint random edits")
    rng = np.random.default_rng(seed)

    def coefficients(y):
        return LogisticRegression(random_state=seed, max_iter=1000).fit(x, y).coef_[0]

    weights = coefficients(labels)
    null = coefficients(rng.permutation(labels))
    order = np.argsort(-np.abs(weights), kind="stable")
    selected = order[:budget].tolist()
    random = rng.choice(order[budget:], size=budget, replace=False).tolist()
    evidence = []
    for i in selected + random:
        sign = 1 if weights[i] > 0 else -1
        location = _localize(code, rows, i, sign)
        supported = abs(weights[i]) > np.abs(null).max() and location["hits"] > 0
        evidence.append(
            {
                "index": i,
                "coefficient": float(weights[i]),
                "shuffled": float(null[i]),
                "name": ("tube_candidate" if supported else "ambiguous"),
                "development_location": location,
                "sign": sign,
            }
        )
    return selected, random, evidence


def _effects(model, method, values, head, original, selected, random, atol):
    code = model.encode(values, method)
    reconstruction = model.decode(code, method)
    residual = values - reconstruction
    drift = original - logits(head, reconstruction)
    torch.testing.assert_close(logits(head, reconstruction + residual), original, atol=atol, rtol=0)
    effects = {}
    for control, ids in (("selected", selected), ("random", random)):
        edited = code.clone()
        edited[..., ids] = 0
        changed = model.decode(edited, method) + residual
        effects[control] = original - logits(head, changed)
        edited[..., ids] = code[..., ids]
        restored = logits(head, model.decode(edited, method) + residual)
        torch.testing.assert_close(restored, original, atol=atol, rtol=0)
    return code, drift, effects


def _risk(batches, raw, effects, annotations, replicates):
    p = [v.double().sigmoid().numpy() for v in raw]
    truth = [np.array([r.disease for r in rows]) for rows in annotations]
    errors = [(v >= 0.5) != y for v, y in zip(p[:2], truth[:2])]
    if any(np.unique(y).size != 2 for y in errors):
        raise ValueError("Development and calibration each require correct and incorrect decisions")
    matrix = [np.column_stack((v, abs(v - 0.5), e.abs().numpy())) for v, e in zip(p, effects)]
    scores = {}
    for name, width in (("baseline", 2), ("augmented", 3)):
        params = _train(matrix[0][:, :width], errors[0], matrix[1][:, :width], errors[1], 42, 1.0)
        scores[name] = _score(matrix[2][:, :width], params)
    groups = [f"ptx_{int(r.disease)}_tube_{int(r.tube)}" for r in annotations[2]]
    return benchmark(
        {"scores": scores, "probabilities": p[2], "threshold": 0.5},
        truth=truth[2],
        groups=groups,
        keys=batches[2].keys,
        patients=batches[2].patients,
        seed=42,
        replicates=replicates,
    )


def study(
    dev,
    calibration,
    test,
    labels,
    head,
    *,
    width=16,
    k=2,
    steps=100,
    budget=1,
    seeds=(7, 13, 41),
    replicates=1000,
    atol=1e-5,
):
    """Use a deterministic frozen scalar logit head and aligned annotated splits."""
    check_splits(dev, test, calibration)
    if (
        len(set(seeds)) < 3
        or len(set(seeds)) != len(seeds)
        or type(budget) is not int
        or budget < 1
        or not np.isfinite(atol)
        or atol < 0
    ):
        raise ValueError("Require three distinct seeds, positive budget and finite tolerance")
    batches = (dev, calibration, test)
    annotations = [_labels(b, labels) for b in batches]
    values = [b.values.detach().float() for b in batches]
    original = [logits(head, x) for x in values]
    records = []
    for seed in seeds:
        model = fit(dev, Config(dev.layer, width, k, steps, seed=seed))
        for method in ("sparse", "channels", "pca"):
            selected, random, evidence = _selection(
                model.encode(values[0], method), annotations[0], budget, seed
            )
            measured = [
                _effects(model, method, x, head, base, selected, random, atol)
                for x, base in zip(values, original)
            ]
            code, drift, effects = measured[2]
            for item in evidence:
                item["test_location"] = _localize(code, annotations[2], item["index"], item["sign"])
            controls = {}
            for name, change in effects.items():
                risk = _risk(
                    batches, original, [m[2][name] for m in measured], annotations, replicates
                )
                controls[name] = {
                    "mean_effect": change.mean().item(),
                    "mean_absolute_effect": change.abs().mean().item(),
                    "risk": risk,
                }
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "config": asdict(model.config),
                    "reconstruction_mae": drift.abs().mean().item(),
                    "reconstruction_effect": drift.mean().item(),
                    "selected": selected,
                    "random": random,
                    "evidence": evidence,
                    "controls": controls,
                    "head_calls_per_exam": 6,
                }
            )
    summary = []
    for method in ("sparse", "channels", "pca"):
        runs = [r for r in records if r["method"] == method]
        for name in ("selected", "random"):
            controls = [r["controls"][name] for r in runs]
            effects = [c["mean_effect"] for c in controls]
            delta = [c["risk"]["primary"]["risk_difference"] for c in controls]
            rates = [
                e["test_location"]["hit_rate"]
                for r in runs
                for e in r["evidence"]
                if e["index"] in r[name] and e["test_location"]["eligible"]
            ]
            summary.append(
                {
                    "method": method,
                    "control": name,
                    "effect": fmean(effects),
                    "absolute_effect": fmean(c["mean_absolute_effect"] for c in controls),
                    "effect_sd": pstdev(effects),
                    "risk_difference": fmean(delta),
                    "risk_difference_sd": pstdev(delta),
                    "localization": fmean(rates) if rates else None,
                    "localization_sd": pstdev(rates) if rates else None,
                }
            )
    return {
        "version": 1,
        "target": "chest_tube",
        "budget": budget,
        "atol": atol,
        "shared_head_calls_per_exam": 1,
        "checkpoint": dev.checkpoint,
        "preprocessing": dev.preprocessing,
        "runs": records,
        "summary": summary,
    }
