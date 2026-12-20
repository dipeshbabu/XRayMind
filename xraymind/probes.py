"""Development-only linear concept discovery on ordered activation exports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .activations import _hash_file, _read_manifest


@dataclass(frozen=True)
class Annotation:
    patient: str
    split: str
    label: int
    mask: np.ndarray | None = None  # Binary, in original image coordinates.


def align_mask(mask, shape):
    """Mirror XRayCenterCrop then sample at the centers of feature cells."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a nonempty binary image mask")
    side = min(mask.shape)
    axes = []
    for original, output in zip(mask.shape, shape, strict=True):
        start = original // 2 - side // 2
        axes.append(start + ((np.arange(output) + 0.5) * side / output).astype(int))
    return mask[np.ix_(*axes)].astype(bool)


def _batches(path, manifest):
    for i, item in enumerate(manifest["shards"]):
        name = f"part-{i:06d}.pt"
        file = path.parent / name
        if item["file"] != name or _hash_file(file) != item["sha256"]:
            raise ValueError("Invalid activation shard")
        tensors = torch.load(file, map_location="cpu", weights_only=True)
        for layer in manifest["config"]["layers"]:
            t = tensors[layer]
            if (t.ndim not in (2, 4) or len(t) != len(item["keys"])
                    or list(t.shape) != item["tensors"][layer]["shape"]
                    or not torch.isfinite(t).all()):
                raise ValueError("Invalid feature tensor")
        yield item["keys"], tensors


def _partition(manifest, annotations):
    keys = [k for shard in manifest["shards"] for k in shard["keys"]]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(annotations):
        raise ValueError("Expected one annotation per unique activation key")
    patients = {}
    for key in keys:
        row = annotations[key]
        if (not isinstance(row.patient, str) or not row.patient or row.patient != row.patient.strip()
                or row.split not in ("development", "test")
                or row.label not in (0, 1)):
            raise ValueError("Expected a patient, development/test split and binary label")
        if patients.setdefault(row.patient, row.split) != row.split:
            raise ValueError("Patient leakage across splits")
    labels = np.array([annotations[k].label for k in keys], dtype=int)
    dev = np.array([annotations[k].split == "development" for k in keys])
    if len(np.unique(labels[dev])) != 2 or dev.all():
        raise ValueError("Need both development classes and a held-out test set")
    return keys, labels, dev


def _fit(x, y):
    return LogisticRegression(solver="liblinear", random_state=0, max_iter=1000).fit(x, y)


def _bootstrap(x, y, patients, seed):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, patient in enumerate(patients):
        groups.setdefault(patient, []).append(i)
    groups = list(groups.values())
    for _ in range(100):
        draw = rng.integers(len(groups), size=len(groups))
        rows = np.concatenate([groups[i] for i in draw])
        if np.unique(y[rows]).size == 2:
            return _fit(x[rows], y[rows]).coef_[0]
    raise ValueError("Could not draw a two-class patient bootstrap")


def _metrics(y, score):
    if len(np.unique(y)) < 2:
        return dict(auroc=None, auprc=None, reason="single_class_test")
    return dict(auroc=float(roc_auc_score(y, score)),
                auprc=float(average_precision_score(y, score)))


def _layer(x, y, dev, patients, seeds, k):
    if k > x.shape[1]:
        raise ValueError("Requested more channels than available")
    scaler = StandardScaler().fit(x[dev])
    train, test = scaler.transform(x[dev]), scaler.transform(x[~dev])
    labels = y[dev]
    coefs = np.stack([_bootstrap(train, labels, patients, seed) for seed in seeds])
    ranking = np.argsort(-np.abs(coefs).mean(axis=0), kind="stable")
    chosen = ranking[:k]
    probe = _fit(train[:, chosen], labels)
    scores = probe.decision_function(test[:, chosen])
    controls = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        random = rng.choice(train.shape[1], size=k, replace=False)
        shuffled = rng.permutation(labels)
        null = np.stack([_bootstrap(train, shuffled, patients, s) for s in seeds])
        null_ids = np.argsort(-np.abs(null).mean(axis=0), kind="stable")[:k]
        control = {"seed": seed}
        for name, ids, target in (("random", random, labels), ("shuffled", null_ids, shuffled)):
            model = _fit(train[:, ids], target)
            control[name] = dict(channels=ids.tolist(),
                                 **_metrics(y[~dev], model.decision_function(test[:, ids])))
        controls.append(control)
    features = [
        dict(channel=int(c), coefficient=float(probe.coef_[0, i]),
             bootstrap_mean=float(coefs[:, c].mean()), bootstrap_sd=float(coefs[:, c].std()),
             bootstrap_coefficients=coefs[:, c].tolist())
        for i, c in enumerate(chosen)
    ]
    counts = {name: np.bincount(y[mask], minlength=2).tolist()
              for name, mask in (("development", dev), ("test", ~dev))}
    table = dict(features=features, class_counts=counts, controls=controls,
                 selected=_metrics(y[~dev], scores))
    return table, (chosen, scaler.scale_[chosen], scaler.mean_[chosen], probe.coef_[0])


def _localize(path, manifest, annotations, fitted, tables):
    """Score peak positive-class evidence on annotated positive test images."""
    positives = [a for a in annotations.values() if a.split == "test" and a.label == 1]
    annotated = sum(a.mask is not None for a in positives)
    for layer in fitted:
        tables[layer]["localization"] = dict(
            positives=len(positives), annotated=annotated, eligible=0, hits=0,
            hit_rate=None, reason="pooled" if manifest["config"]["mode"] == "pooled"
            else ("no_annotations" if not annotated else "no_spatial_map"))
    if not annotated or manifest["config"]["mode"] == "pooled":
        return
    for keys, batch in _batches(path, manifest):
        for layer, (ids, scale, mean, coef) in fitted.items():
            if batch[layer].ndim != 4:
                continue
            out = tables[layer]["localization"]
            for i, key in enumerate(keys):
                a = annotations[key]
                if a.split != "test" or not a.label or a.mask is None:
                    continue
                maps = batch[layer][i, ids.tolist()].double().numpy()
                mask = align_mask(a.mask, maps.shape[1:])
                if not mask.any():
                    if not out["eligible"]:
                        out["reason"] = "no_visible_mask"
                    continue
                evidence = np.einsum("c,chw->hw", coef / scale, maps - mean[:, None, None])
                out["eligible"] += 1
                out["hits"] += int(mask.flat[evidence.argmax()])
                out["hit_rate"] = out["hits"] / out["eligible"]
                out["reason"] = None


def discover(manifest_path, annotations: dict[str, Annotation], *, target: str,
             k: int, seeds=(0, 1, 2)) -> dict:
    """Fit one concept across all layers. Only development rows influence selection."""
    path = Path(manifest_path)
    manifest = _read_manifest(path)
    config = manifest["config"]
    seeds = list(seeds)
    if not manifest["complete"] or config["version"] != 1:
        raise ValueError("Expected a complete v1 export")
    if (not target.strip() or type(k) is not int or k < 1 or len(set(seeds)) < 2
            or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError("Supply a target, positive k and distinct nonnegative seeds")
    keys, labels, dev = _partition(manifest, annotations)
    patients = [annotations[key].patient for key, keep in zip(keys, dev) if keep]
    parts = {layer: [] for layer in config["layers"]}
    for _, batch in _batches(path, manifest):
        for layer, values in parts.items():
            t = batch[layer]
            pooled = t.mean((2, 3)) if t.ndim == 4 else t
            values.append(pooled.double().numpy())
    tables, fitted = {}, {}
    for layer, values in parts.items():
        tables[layer], fitted[layer] = _layer(
            np.concatenate(values), labels, dev, patients, seeds, k)
    _localize(path, manifest, annotations, fitted, tables)
    return dict(version=1, status="candidate_decodability_only", target=target, seeds=seeds,
                k=k, ranking="mean absolute patient-bootstrap coefficient, ties by index",
                auprc_method="average_precision", localization_metric="pointing_game",
                checkpoint_sha256=config["checkpoint_sha256"],
                preprocessing_sha256=config["preprocessing_sha256"], layers=tables)


def selected_channels(report):
    """Return only the frozen candidate indices for downstream interventions."""
    return {name: [f["channel"] for f in row["features"]]
            for name, row in report["layers"].items()}
