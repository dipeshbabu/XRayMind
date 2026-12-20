"""Paired evaluation of frozen failure rankings on held-out examinations."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .selective import selective_curve_for_label


GROUPS = tuple(f"ptx_{d}_tube_{t}" for d in (0, 1) for t in (0, 1))


def _probabilities(values, n):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (n,) or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
        raise ValueError("Expected one finite probability in [0, 1] per exam")
    return arr


def _order(scores, keys):
    # Opaque, unique input keys keep equal-score rankings invariant to row order.
    return np.lexsort((keys, scores))


def _count(n):
    return (4 * n + 4) // 5


def _paired_interval(errors, baseline, augmented, keys, patients, seed, replicates):
    blocks = {}
    for i, patient in enumerate(patients):
        blocks.setdefault(patient, []).append(i)
    clusters = [np.asarray(blocks[p]) for p in sorted(blocks)]
    rng = np.random.default_rng(seed)
    risks = np.empty((replicates, 2))
    for i in range(replicates):
        draw = rng.integers(len(clusters), size=len(clusters))
        rows = np.concatenate([clusters[j] for j in draw])
        k = _count(len(rows))
        # A repeated patient contributes all exams again to both rankings.
        a = rows[_order(augmented[rows], keys[rows])[:k]]
        b = rows[_order(baseline[rows], keys[rows])[:k]]
        risks[i] = errors[b].mean(), errors[a].mean()
    bounds = np.percentile(risks, [2.5, 97.5], axis=0).T.tolist()
    delta = np.percentile(risks[:, 1] - risks[:, 0], [2.5, 97.5]).tolist()
    return delta, bounds


def _method(name, score, keys, y, p, threshold, groups, errors, misses, confident):
    n = len(y)
    order = _order(score, keys)
    k = _count(n)
    # The existing evaluator accepts confidence in descending order. Pass a
    # strict order to avoid unstable score ties or loss of precision in 1-score.
    confidence = np.empty(n)
    confidence[order] = np.arange(n, 0, -1) / n
    cutoff = selective_curve_for_label(
        y, p, name, threshold=threshold, coverage_grid=[0.8], confidence=confidence
    ).iloc[0]
    selected = order[:k]
    risks = np.cumsum(errors[order]) / np.arange(1, n + 1)
    curve = [dict(retained=i, coverage=i / n, risk=float(risk))
             for i, risk in enumerate(risks, 1)]
    subgroups = {}
    for group in (*GROUPS, *sorted(set(groups) - set(GROUPS))):
        total = int(np.sum(groups == group))
        kept = selected[groups[selected] == group]
        subgroups[group] = dict(
            exams=total, retained=len(kept), errors=int(errors[kept].sum()),
            coverage=len(kept) / total if total else None,
            risk=float(errors[kept].mean()) if len(kept) else None,
        )
    defined = np.unique(errors).size == 2
    return dict(
        retained=int(cutoff["n_evaluated"]), coverage=float(cutoff["coverage"]),
        risk=float(cutoff["selective_risk"]), errors=int(errors[selected].sum()),
        aurc=float(risks.mean()),
        error_auroc=float(roc_auc_score(errors, score)) if defined else None,
        error_auprc=float(average_precision_score(errors, score)) if defined else None,
        undefined_reason=None if defined else "single_error_class",
        high_confidence_errors_retained=int(confident[selected].sum()),
        high_confidence_misses_retained=int(misses[selected].sum()),
        subgroups=subgroups, curve=curve,
    )


def benchmark(predictions, *, truth, patients, groups, keys, seed=42, replicates=1000,
              allow_unknown_tubes=False):
    """Compare failure probabilities (higher means defer) at 80% coverage.

    Rows must be aligned across inputs. Ground truth and subgroups are used
    solely for evaluation. Only aggregate values enter the returned report.
    """
    n = len(keys)
    if not n or any(len(v) != n for v in (truth, patients, groups)):
        raise ValueError("Expected nonempty aligned rows")
    if (any(isinstance(seq, (str, bytes)) for seq in (patients, keys))
            or any(not isinstance(x, str) or not x or x != x.strip() for seq in (patients, keys) for x in seq)):
        raise ValueError("Patient and sample keys must be nonempty strings without surrounding whitespace")
    if len(set(keys)) != n:
        raise ValueError("Sample keys must be unique")
    if type(seed) is not int or seed < 0 or type(replicates) is not int or replicates < 1:
        raise ValueError("Expected nonnegative integer seed and positive replicate count")
    y = np.asarray(truth)
    if y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary pathology truth")
    y = y.astype(int)
    valid = set(GROUPS)
    if allow_unknown_tubes:
        valid.update({"ptx_0_tube_unknown", "ptx_1_tube_unknown"})
    if any(g not in valid or not g.startswith(f"ptx_{label}_") for g, label in zip(groups, y)):
        raise ValueError("Expected a disease and tube subgroup consistent with truth")
    groups, keys = np.asarray(groups), np.asarray(keys)
    p = _probabilities(predictions["probabilities"], n)
    threshold = float(predictions["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid frozen threshold")
    rankings = predictions["scores"]
    if not {"baseline", "augmented"} <= set(rankings):
        raise ValueError("Both baseline and augmented are required")
    if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) for name in rankings):
        raise ValueError("Use short method names without spaces or paths")
    scores = {name: _probabilities(values, n) for name, values in rankings.items()}
    positive = p >= threshold
    errors = positive != y
    confident = errors & (np.where(positive, p, 1 - p) >= 0.9)
    misses = confident & ~positive
    methods = {
        name: _method(name, score, keys, y, p, threshold, groups, errors, misses, confident)
        for name, score in scores.items()
    }
    delta = methods["augmented"]["risk"] - methods["baseline"]["risk"]
    ci, bounds = _paired_interval(
        errors, scores["baseline"], scores["augmented"], keys, patients, seed, replicates
    )
    for method in methods.values():
        method["risk_ci95"] = None
    for name, interval in zip(("baseline", "augmented"), bounds):
        methods[name]["risk_ci95"] = interval
    return dict(
        version=1,
        config=dict(threshold=threshold, target_coverage=0.8, rounding="ceil",
                    ranking="ascending failure probability then ascending sample key",
                    bootstrap="paired patient percentile", seed=seed, replicates=replicates,
                    high_confidence=0.9, auprc="average precision", aurc="mean prefix risk"),
        cohort=dict(exams=n, patients=len(set(patients)), errors=int(errors.sum()),
                    high_confidence_errors=int(confident.sum()),
                    high_confidence_misses=int(misses.sum())),
        primary=dict(risk_difference=delta, direction="augmented minus baseline", ci95=ci,
                     retained=_count(n), coverage=_count(n) / n),
        methods=methods,
    )


def export_benchmark(report, destination):
    """Write an aggregate JSON record plus tidy CSVs into a new directory."""
    root = Path(destination)
    payload = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    root.mkdir(parents=True, exist_ok=False)
    (root / "report.json").write_text(payload + "\n", encoding="utf-8")
    for section in ("curves", "subgroups", "methods"):
        with (root / f"{section}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for name, method in report["methods"].items():
                if section == "curves":
                    rows = method["curve"]
                elif section == "subgroups":
                    rows = [dict(group=g, **row) for g, row in method["subgroups"].items()]
                else:
                    rows = [{k: v for k, v in method.items() if k not in ("curve", "subgroups")}]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["method", *rows[0]])
                    writer.writeheader()
                writer.writerows(dict(method=name, **row) for row in rows)
    return root
