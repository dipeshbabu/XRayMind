"""Locked two-checkpoint by two-cohort validation for binary pneumothorax."""
from __future__ import annotations

import hashlib
import platform
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor, nn

from .risk_benchmark import benchmark


TARGET = "Pneumothorax"


@dataclass(frozen=True)
class Exam:
    key: str
    patient: str
    view: str
    image: object
    label: str
    tube: int | None = None


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    access: str
    target: str
    labels: dict[str, int | None]
    exams: Sequence[Exam]
    overlap: dict[str, str]  # checkpoint name -> known, excluded, or unknown


@dataclass(frozen=True)
class Pipeline:
    name: str
    module: nn.Module
    classifier: str  # path to the classifier within the scoring module
    preprocessing: str
    transform: Callable[[object], Tensor]
    threshold: float
    target: str = TARGET


def _fingerprint(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(str((name, list(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _lock(pipeline):
    module = pipeline.module
    if pipeline.target != TARGET or getattr(module, "target", None) != pipeline.target:
        raise ValueError("Checkpoint target mismatch")
    if not pipeline.preprocessing or getattr(module, "preprocessing", None) != pipeline.preprocessing:
        raise ValueError("Preprocessing mismatch")
    if not 0 < pipeline.threshold < 1 or not pipeline.name.strip():
        raise ValueError("Invalid decision threshold or checkpoint name")
    if any(m.training for m in module.modules()):
        raise ValueError("Scoring module must stay in evaluation mode")
    return dict(name=pipeline.name, threshold=pipeline.threshold, target=pipeline.target,
                preprocessing=pipeline.preprocessing, classifier=pipeline.classifier,
                checkpoint_sha256=_fingerprint(module.get_submodule(pipeline.classifier)),
                pipeline_sha256=_fingerprint(module))


def _cohort(dataset, reserved, keys):
    if dataset.target != TARGET or not dataset.version.strip() or not dataset.access.strip():
        raise ValueError("Invalid dataset target, version or access record")
    if set(v for v in dataset.labels.values() if v is not None) != {0, 1}:
        raise ValueError("Provide both binary label mappings")
    patients, rows, excluded = set(), [], Counter()
    for exam in dataset.exams:
        if (not exam.key.strip() or exam.key in keys or not exam.patient.strip()
                or exam.patient != exam.patient.strip() or exam.key != exam.key.strip()):
            raise ValueError("Missing identity or duplicate study key")
        keys.add(exam.key)
        if exam.patient in reserved:
            raise ValueError("Patient overlap across partitions")
        patients.add(exam.patient)
        if exam.label not in dataset.labels or exam.tube not in (0, 1, None):
            raise ValueError("Unmapped label or invalid tube annotation")
        label = dataset.labels[exam.label]
        if exam.view not in ("AP", "PA"):
            excluded["view"] += 1
        elif label is None:
            excluded["uncertain_label"] += 1
        else:
            rows.append((exam, int(label)))
    if not rows:
        raise ValueError("Empty evaluation cohort")
    reserved.update(patients)
    return sorted(rows, key=lambda row: row[0].key), dict(excluded)


@torch.no_grad()
def _run(pipeline, rows, batch_size):
    """The scorer receives only transformed image batches, never annotations."""
    model = pipeline.module
    devices = {t.device for t in (*model.parameters(), *model.buffers())}
    if len(devices) > 1:
        raise ValueError("Use a single device per pipeline")
    device = next(iter(devices), torch.device("cpu"))
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if tracemalloc.is_tracing():
        raise RuntimeError("Use a dedicated process for memory profiling")
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1

    outputs = []
    tracemalloc.start()
    try:
        start = time.perf_counter()
        with model.get_submodule(pipeline.classifier).register_forward_hook(count):
            for index in range(0, len(rows), batch_size):
                batch = rows[index:index + batch_size]
                x = torch.stack([pipeline.transform(e.image) for e, _ in batch]).to(device)
                scores = model(x)
                if not isinstance(scores, Tensor) or scores.shape != (len(batch), 3):
                    raise ValueError("Expected three scores per study")
                outputs.append(scores.detach().cpu().clone())
        if gpu:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if not calls:
        raise ValueError("Classifier was not invoked")
    probability, baseline, augmented = torch.cat(outputs).T.tolist()
    predictions = dict(probabilities=probability, threshold=pipeline.threshold,
                       scores=dict(baseline=baseline, augmented=augmented))
    cost = dict(classifier_forwards=calls, seconds=elapsed, ms_per_exam=1000 * elapsed / len(rows),
                peak_python_bytes=peak, peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
                device=str(device), hardware=torch.cuda.get_device_name(device) if gpu else
                (platform.processor() or platform.machine()), torch=str(torch.__version__))
    return predictions, cost


def validate_external(pipelines, datasets, *, reserved_patients, batch_size=8,
                      seed=42, replicates=1000):
    """Evaluate two fixed scoring pipelines on original and external cohorts.

    Return aggregate data only. Supply a common linkage space for all partitions.
    """
    if len(pipelines) != 2 or len(datasets) != 2 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected two pipelines, two datasets and a positive batch size")
    locks = [_lock(p) for p in pipelines]
    if len({p.name for p in pipelines}) != 2 or len({p["checkpoint_sha256"] for p in locks}) != 2:
        raise ValueError("Provide two distinct named checkpoints")
    if len({d.name for d in datasets}) != 2 or any(not d.name.strip() for d in datasets):
        raise ValueError("Provide distinct named datasets")
    if isinstance(reserved_patients, (str, bytes)):
        raise ValueError("Supply a collection of reserved patient keys")
    reserved, keys = set(reserved_patients), set()
    if not reserved or any(not isinstance(p, str) or not p or p != p.strip() for p in reserved):
        raise ValueError("Supply development, calibration and donor patient keys")
    cohorts, metadata = [], []
    for d in datasets:
        rows, exclusions = _cohort(d, reserved, keys)
        overlap = {p.name: d.overlap.get(p.name, "unknown") for p in pipelines}
        if not set(overlap.values()) <= {"known", "excluded", "unknown"}:
            raise ValueError("Invalid pretraining overlap status")
        metadata.append(dict(name=d.name, version=d.version, access=d.access,
                             labels=dict(d.labels), exclusions=exclusions, overlap=overlap))
        cohorts.append(rows)

    config = dict(version=1, checkpoints=locks, datasets=metadata, target=TARGET,
                  views=["AP", "PA"], seed=seed, replicates=replicates,
                  batch_size=batch_size, external_recalibration=False)
    cells = []
    for d, rows in zip(datasets, cohorts):
        truth = [label for _, label in rows]
        groups = [f"ptx_{y}_tube_{int(e.tube) if e.tube is not None else 'unknown'}" for e, y in rows]
        for p, lock in zip(pipelines, locks):
            if _lock(p) != lock:
                raise ValueError("Pipeline changed before evaluation")
            predictions, cost = _run(p, rows, batch_size)
            if _lock(p) != lock:
                raise ValueError("Pipeline changed during evaluation")
            result = benchmark(predictions, truth=truth, patients=[e.patient for e, _ in rows],
                               groups=groups, keys=[e.key for e, _ in rows], seed=seed,
                               replicates=replicates, allow_unknown_tubes=True)
            decisions = [int(value >= p.threshold) for value in predictions["probabilities"]]
            result["cohort"].update(
                tube_unknown=sum(e.tube is None for e, _ in rows),
                false_positive=sum(a > b for a, b in zip(decisions, truth)),
                false_negative=sum(a < b for a, b in zip(decisions, truth)))
            cells.append(dict(dataset=d.name, checkpoint=p.name, cost=cost, result=result))
    # Cells are cohort-major, with checkpoints in the original input order.
    contrasts = {}
    for method in ("baseline", "augmented"):
        a, b, c, d = [cell["result"]["methods"][method]["risk"] for cell in cells]
        contrasts[method] = dict(
            checkpoint_change_original=b - a, checkpoint_change_external=d - c,
            cohort_change_original=c - a, cohort_change_second=d - b,
            difference_in_differences=(d - c) - (b - a))
    return dict(config=config, cells=cells, risk_contrasts=contrasts)
