"""Prospective error prediction with a separate calibration partition."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Effects:
    """Per query, each layer stores paired [tube, pathology] effects per donor."""
    protocol: dict
    rows: list[dict]


@dataclass(frozen=True)
class Inputs:
    probabilities: np.ndarray
    embeddings: np.ndarray
    effects: Effects
    predicted_tube: np.ndarray | None = None
    ensemble: np.ndarray | None = None  # samples x models


def prospective_effects(adapter, manifest, queries, donors, *, tube_channels,
                        pathology_channels, pathology="Pneumothorax"):
    """Use sorted query and donor batches with a prospective donor manifest."""
    if manifest.mode != "prospective" or len(manifest.matches) != len(queries):
        raise ValueError("Expected one prospective match per query")
    if not tube_channels or set(tube_channels) != set(pathology_channels):
        raise ValueError("Both concepts must cover the same layers")
    layers = sorted(tube_channels)
    pairs = {name: [list(tube_channels[name]), list(pathology_channels[name])]
             for name in layers}
    for tube, disease in pairs.values():
        if not tube or len(tube) != len(disease):
            raise ValueError("Match the channel budget per layer")
    rows = []
    for i, match in enumerate(manifest.matches):
        if (match.query != i or match.arm != "view" or len(match.donors) > manifest.draws
                or len(set(match.donors)) != len(match.donors)
                or any(j < 0 or j >= len(donors) for j in match.donors)):
            raise ValueError("Invalid prospective query order, arm or donor offsets")
        row = {name: [] for name in layers}
        for j in match.donors:
            for name, sets in pairs.items():
                row[name].append([
                    adapter.patch(queries[i:i+1], donors[j:j+1], layer=name,
                                  channels=ids, pathology=pathology).effect.item()
                    for ids in sets
                ])
        rows.append(row)
    return Effects(dict(mode="prospective", layers=pairs, pathology=pathology,
                        donor_fingerprint=manifest.donor_fingerprint,
                        seed=manifest.seed, draws=manifest.draws), rows)


def _prob(values, shape):
    x = np.asarray(values, dtype=float)
    if x.shape != shape or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected aligned finite probabilities in [0, 1]")
    return x


def _interventions(effects, n):
    protocol = effects.protocol
    if (protocol.get("mode") != "prospective" or not protocol["layers"]
            or protocol["draws"] < 1 or len(effects.rows) != n):
        raise ValueError("Invalid prospective effects")
    names = sorted(protocol["layers"])
    sensitivity, layerwise, relative = [], [], []
    for row in effects.rows:
        if set(row) != set(names):
            raise ValueError("Inconsistent layers")
        count = len(row[names[0]])
        if count > protocol["draws"]:
            raise ValueError("Too many donors")
        values = np.asarray([row[name] for name in names], dtype=float)
        if not count:
            if values.size:
                raise ValueError("Inconsistent donor counts")
            values = np.zeros((len(names), 1, 2))
        if values.shape != (len(names), max(1, count), 2) or not np.isfinite(values).all():
            raise ValueError("Expected finite paired effects per donor and layer")
        sensitivity.append([count / protocol["draws"], float(count == 0),
                            *values.std(axis=1).mean(axis=0)])
        layerwise.append(values.mean(axis=1).ravel())
        tube, disease = np.abs(values).mean(axis=(0, 1))
        total = tube + disease
        relative.append([tube / total if total else 0., float(total == 0)])
    return {"donor_sensitivity": np.array(sensitivity), "layerwise": np.array(layerwise),
            "relative_reliance": np.array(relative)}


def _features(data, threshold):
    n = len(data.probabilities)
    p = _prob(data.probabilities, (n,))
    emb = np.asarray(data.embeddings, dtype=float)
    if (not n or emb.ndim != 2 or len(emb) != n or not emb.shape[1]
            or not np.isfinite(emb).all()):
        raise ValueError("Expected finite embeddings, one row per sample")
    blocks = {"probability": p[:, None], "margin": np.abs(p[:, None] - threshold),
              "entropy": (-xlogy(p, p) - xlogy(1-p, 1-p))[:, None], "embedding": emb}
    if data.predicted_tube is not None:
        blocks["predicted_tube"] = _prob(data.predicted_tube, (n,))[:, None]
    if data.ensemble is not None:
        ensemble = np.asarray(data.ensemble)
        if ensemble.ndim != 2 or ensemble.shape[1] < 2:
            raise ValueError("Provide at least two ensemble members")
        blocks["disagreement"] = _prob(ensemble, (n, ensemble.shape[1])).std(axis=1)[:, None]
    return blocks, _interventions(data.effects, n)


def _errors(data, truth, threshold):
    labels = np.asarray(truth)
    if labels.shape != (len(data.probabilities),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary outcomes")
    y = (np.asarray(data.probabilities) >= threshold) != labels
    if np.unique(y).size != 2:
        raise ValueError("Both correct and incorrect predictions required per fitting split")
    return y.astype(int)


def _linear(x, y, seed, strength):
    model = LogisticRegression(C=strength, solver="liblinear", max_iter=2000,
                               random_state=seed).fit(x, y)
    return dict(weights=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))


def _apply(x, params):
    return x @ np.asarray(params["weights"]) + params["intercept"]


def _train(x, y, cal, errors, seed, strength):
    scaler = StandardScaler().fit(x)
    linear = _linear(scaler.transform(x), y, seed, strength)
    logits = _apply(scaler.transform(cal), linear)
    platt = _linear(logits[:, None], errors, seed, 1.)
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                linear=linear, calibration=platt)


def _score(x, params):
    z = (x - params["mean"]) / params["scale"]
    return expit(_apply(_apply(z, params["linear"])[:, None], params["calibration"])).tolist()


def _schema(data, blocks):
    return dict(protocol=data.effects.protocol, widths={k: v.shape[1] for k, v in blocks.items()},
                ensemble_size=0 if data.ensemble is None else np.shape(data.ensemble)[1])


def _matrix(blocks, names):
    return np.column_stack([blocks[name] for name in names])


def fit_failure_models(development: Inputs, calibration: Inputs, *, development_truth,
                       calibration_truth, development_patients, calibration_patients,
                       threshold=.5, seed=42, strength=1., oracle_tubes=None):
    """Return JSON parameters. Test labels and test cases are never needed."""
    if not 0 < threshold < 1 or not np.isfinite(strength) or strength <= 0:
        raise ValueError("Invalid disease threshold or regularization")
    if (any(isinstance(keys, (str, bytes)) for keys in (development_patients, calibration_patients))
            or any(not isinstance(key, str) or not key or key != key.strip()
                   for keys in (development_patients, calibration_patients) for key in keys)
            or len(development_patients) != len(development.probabilities)
            or len(calibration_patients) != len(calibration.probabilities)
            or set(development_patients).intersection(calibration_patients)):
        raise ValueError("Expected aligned, disjoint patient partitions")
    base, effects = _features(development, threshold)
    cal_base, cal_effects = _features(calibration, threshold)
    blocks, cal = {**base, **effects}, {**cal_base, **cal_effects}
    schema = _schema(development, blocks)
    if _schema(calibration, cal) != schema:
        raise ValueError("Calibration schema differs from development")
    y = _errors(development, development_truth, threshold)
    errors = _errors(calibration, calibration_truth, threshold)
    specs = {name: [name] for name in base if name != "probability"}
    specs.update(baseline=list(base), augmented=list(blocks))
    for omitted in effects:
        specs["without_" + omitted] = [name for name in blocks if name != omitted]
    models = {}
    for name, columns in specs.items():
        models[name] = _train(_matrix(blocks, columns), y, _matrix(cal, columns),
                              errors, seed, strength)
    artifact = dict(version=1, threshold=threshold, seed=seed, strength=strength,
                    schema=deepcopy(schema), columns=specs, models=models)
    if oracle_tubes is not None:
        train_tube, cal_tube = oracle_tubes
        artifact["oracle"] = _train(_binary(train_tube, len(y)), y,
                                    _binary(cal_tube, len(errors)), errors, seed, strength)
    return artifact


def _binary(values, n):
    x = _prob(values, (n,))
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Expected binary tube annotations")
    return x[:, None]


def score_oracle(artifact, annotated_tubes):
    """Separate retrospective comparison, never part of prospective output."""
    return _score(_binary(annotated_tubes, len(annotated_tubes)), artifact["oracle"])


def predict_failures(artifact, inputs: Inputs):
    """Higher scores indicate greater risk of misclassification."""
    base, effects = _features(inputs, artifact["threshold"])
    blocks = {**base, **effects}
    if artifact["version"] != 1 or artifact["schema"] != _schema(inputs, blocks):
        raise ValueError("Incompatible scoring schema or donor protocol")
    scores = {name: _score(_matrix(blocks, names), artifact["models"][name])
              for name, names in artifact["columns"].items()}
    return dict(scores=scores, probabilities=np.asarray(inputs.probabilities).tolist(),
                threshold=artifact["threshold"])
