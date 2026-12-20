"""Agreement across checkpoints in a common, validated concept space."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class Model:
    """One checkpoint. A direction of -1 reverses the effect sign."""
    name: str
    probabilities: Mapping[str, float]
    effects: Mapping[str, Mapping[str, float]]
    directions: Mapping[str, int]


@dataclass(frozen=True)
class Cohort:
    split: str
    models: Sequence[Model]
    patients: Mapping[str, str]


@dataclass(frozen=True)
class AgreementFit:
    """Private in-memory fit. Keep the split membership out of public reports."""
    schema: tuple
    concepts: tuple[str, ...]
    unsupported: tuple[str, ...]
    shortcuts: tuple[str, ...]
    scales: np.ndarray
    threshold: float
    weights: tuple[float, ...]
    seen_patients: frozenset = field(repr=False)
    seen_studies: frozenset = field(repr=False)


def _names(values):
    return all(isinstance(x, str) and x and x == x.strip() for x in values)


def _schema(cohort, split):
    if cohort.split != split or not cohort.patients:
        raise ValueError(f"Expected a nonempty {split} cohort")
    if not _names(cohort.patients) or not _names(cohort.patients.values()):
        raise ValueError("Expected nonempty study and patient keys")
    names = [m.name for m in cohort.models]
    if len(set(names)) != len(names) or len(names) < 2 or not _names(names):
        raise ValueError("Provide at least two distinct checkpoints")
    for model in cohort.models:
        if model.probabilities.keys() != cohort.patients.keys() or model.effects.keys() != cohort.patients.keys():
            raise ValueError("Unmatched study keys")
        if not _names(model.directions) or any(d not in (-1, 1) for d in model.directions.values()):
            raise ValueError("Expected named concepts with directions +1 or -1")
    return tuple(sorted((m.name, tuple(sorted(m.directions.items()))) for m in cohort.models))


def _arrays(cohort, concepts):
    keys = sorted(cohort.patients)
    models = sorted(cohort.models, key=lambda m: m.name)
    p = np.array([[m.probabilities[k] for m in models] for k in keys], dtype=float)
    try:
        effects = np.array([[[float(m.effects[k][c]) * m.directions[c] for c in concepts]
                             for m in models] for k in keys])
    except KeyError as exc:
        raise ValueError("Missing a validated concept on a matched study") from exc
    if (p.shape != (len(keys), len(models)) or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not np.isfinite(effects).all()):
        raise ValueError("Expected finite effects and probabilities in [0, 1]")
    return keys, p, effects


def _features(p, effects, scales, concepts, shortcuts):
    scaled = effects / scales
    norm = np.abs(scaled).sum(axis=2, keepdims=True)
    vectors = np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm > 0)
    distances = [np.abs(vectors[:, i] - vectors[:, j]).sum(axis=1) / 2
                 for i, j in combinations(range(p.shape[1]), 2)]
    # Common mass must have the same sign across every checkpoint.
    selected = vectors[:, :, [concepts.index(c) for c in shortcuts]]
    shared = np.maximum(selected.min(axis=1), 0) + np.maximum(-selected.max(axis=1), 0)
    return np.column_stack((p.std(axis=1), np.mean(distances, axis=0), shared.sum(axis=1),
                            (norm[:, :, 0] == 0).mean(axis=1)))


def _errors(keys, p, truth, threshold):
    if set(keys) != truth.keys() or any(y not in (0, 1) for y in truth.values()):
        raise ValueError("Expected aligned binary pathology labels")
    return (p.mean(axis=1) >= threshold) != np.array([truth[k] for k in keys])


def fit_agreement(dev: Cohort, cal: Cohort, *, calibration_truth, shortcuts, threshold=.5):
    """Learn effect scales on development and a fixed risk rule on calibration."""
    schema = _schema(dev, "development")
    if _schema(cal, "calibration") != schema or not 0 < threshold < 1:
        raise ValueError("Incompatible checkpoints, concept directions or threshold")
    if (dev.patients.keys() & cal.patients.keys()
            or set(dev.patients.values()).intersection(cal.patients.values())):
        raise ValueError("Overlapping development and calibration partitions")
    supported = [set(m.directions) for m in dev.models]
    common = set.intersection(*supported)
    concepts = tuple(sorted(common))
    unsupported = tuple(sorted(set.union(*supported) - common))
    shortcuts = tuple(sorted(set(shortcuts)))
    if not shortcuts or not set(shortcuts) <= common or not common.difference(shortcuts):
        raise ValueError("Require shared validated shortcuts and at least one comparison concept")
    _, _, reference = _arrays(dev, concepts)
    # One scalar per checkpoint and concept. Preserve signs and exact zero.
    scales = np.abs(reference).mean(axis=0)
    scales[scales == 0] = 1.
    scales.setflags(write=False)
    keys, p, effects = _arrays(cal, concepts)
    errors = _errors(keys, p, calibration_truth, threshold)
    if np.unique(errors).size != 2:
        raise ValueError("Calibration requires both correct predictions and errors")
    x = _features(p, effects, scales, concepts, shortcuts)
    fit = LogisticRegression(C=1., solver="lbfgs", max_iter=1000).fit(x, errors)
    return AgreementFit(
        schema, concepts, unsupported, shortcuts, scales, float(threshold),
        tuple(map(float, fit.coef_[0])),
        frozenset(dev.patients.values()) | frozenset(cal.patients.values()),
        frozenset(dev.patients) | frozenset(cal.patients),
    )


def _held_out(fit, evaluation):
    if _schema(evaluation, "evaluation") != fit.schema:
        raise ValueError("Checkpoint or direction mismatch")
    if (fit.seen_studies.intersection(evaluation.patients)
            or fit.seen_patients.intersection(evaluation.patients.values())):
        raise ValueError("Evaluation must use untouched patients and studies")
    keys, p, effects = _arrays(evaluation, fit.concepts)
    x = _features(p, effects, fit.scales, fit.concepts, fit.shortcuts)
    return keys, p, x


FEATURES = ("prediction_disagreement", "concept_disagreement", "shared_shortcut",
            "zero_vector_fraction")


def agreement_features(fit: AgreementFit, evaluation: Cohort):
    """Private study-level diagnostics. Does not read outcomes or subgroups."""
    keys, _, x = _held_out(fit, evaluation)
    return {key: dict(zip(FEATURES, row.tolist())) for key, row in zip(keys, x)}


def _selected(scores, rows):
    # Sorted study index breaks score ties independently of input order.
    order = np.lexsort((rows, scores[rows]))
    return rows[order[:(4 * len(rows) + 4) // 5]]


def evaluate_agreement(fit: AgreementFit, evaluation: Cohort, *, truth, groups,
                       seed=42, replicates=1000):
    """Compare the frozen augmented ranking to raw ensemble disagreement."""
    keys, p, x = _held_out(fit, evaluation)
    if set(keys) != groups.keys() or not _names(groups.values()):
        raise ValueError("Supply a group for each study, including unknown groups")
    if type(replicates) is not int or replicates < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected a positive replicate count and nonnegative seed")
    errors = _errors(keys, p, truth, fit.threshold)
    subgroup = np.array([groups[k] for k in keys])
    # Ranking is invariant to the fitted intercept and sigmoid.
    scores = {"baseline": x[:, 0], "augmented": x @ fit.weights}
    methods = {}
    for name, score in scores.items():
        keep = _selected(score, np.arange(len(keys)))
        counts = {}
        for label in sorted(set(groups.values())):
            retained = keep[subgroup[keep] == label]
            counts[label] = dict(exams=int((subgroup == label).sum()), retained=len(retained),
                                 errors=int(errors[retained].sum()),
                                 risk=float(errors[retained].mean()) if len(retained) else None)
        methods[name] = dict(risk=float(errors[keep].mean()), retained=len(keep), groups=counts)

    patients = {}
    for i, key in enumerate(keys):
        patients.setdefault(evaluation.patients[key], []).append(i)
    blocks = [np.array(patients[k]) for k in sorted(patients)]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        a = errors[_selected(scores["augmented"], rows)]
        b = errors[_selected(scores["baseline"], rows)]
        deltas.append(float(a.mean() - b.mean()))
    k = methods["baseline"]["retained"]
    return dict(
        version=1, concepts=list(fit.concepts), unsupported=list(fit.unsupported),
        shortcuts=list(fit.shortcuts), checkpoints=[m[0] for m in fit.schema],
        threshold=fit.threshold, seed=seed, replicates=replicates,
        exams=len(keys), patients=len(blocks), methods=methods,
        mean_features=dict(zip(FEATURES, x.mean(axis=0).tolist())),
        primary=dict(risk_difference=methods["augmented"]["risk"] - methods["baseline"]["risk"],
                     ci95=np.percentile(deltas, [2.5, 97.5]).tolist(),
                     retained=k, coverage=k / len(keys)),
    )
