"""Build local CANDID-PTX cohorts from a normalized CSV. See docs/CANDID_PTX.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

from . import DEFAULT_MODEL

FIELDS = ("patient_key", "image_key", "pixel_sha256", "view", "pneumothorax", "chest_tube")
SPLITS = ("development", "calibration", "donor", "test")
WEIGHTS = (60, 10, 10, 20)
TRAINING_SOURCES = {
    "densenet121-res224-all": ["nih", "pc", "chex", "mimic_ch", "google", "openi", "rsna"],
}


@dataclass(frozen=True)
class Image:
    patient_key: str
    image_key: str
    pixel_sha256: str
    view: str
    pneumothorax: int
    chest_tube: int


def _fingerprint(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _eligible(rows: Iterable[Mapping[str, str]]) -> tuple[list[Image], Counter]:
    """Validate identity before filtering so conflicts cannot hide behind missing labels."""
    excluded = Counter()
    seen = {}
    pixels = {}
    images = []
    for line, row in enumerate(rows, 2):
        if set(row) != set(FIELDS) or not all(isinstance(v, str) for v in row.values()):
            raise ValueError(f"Row {line} must contain exactly the six normalized fields")
        patient, key, digest, view, disease, tube = (row[f].strip() for f in FIELDS)
        digest, view = digest.lower(), view.upper()
        if not patient or not key or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid patient key, image key or pixel digest on row {line}")
        record = (patient, digest, view, disease, tube)
        if key in seen:
            if seen[key] != record:
                raise ValueError(f"Conflicting image key on row {line}")
            excluded["duplicate_row"] += 1
            continue
        if digest in pixels:
            raise ValueError(f"Identical pixels under different image keys on row {line}")
        seen[key] = record
        pixels[digest] = key
        if view not in {"AP", "PA"}:
            excluded["unsupported_view"] += 1
        elif disease not in {"0", "1"} or tube not in {"0", "1"}:
            excluded["unknown_label"] += 1
        else:
            images.append(Image(patient, key, digest, view, int(disease), int(tube)))
    return sorted(images, key=lambda image: image.image_key), excluded


def _assign(patients: set[str], seed: int) -> dict[str, str]:
    """Largest remainder allocation with at least one patient per partition."""
    n = len(patients)
    if n < len(SPLITS):
        raise ValueError("At least four eligible patients are required")
    ordered = sorted(patients, key=lambda p: (_fingerprint([seed, p]), p))
    counts = [n * w // 100 for w in WEIGHTS]
    ranks = sorted(range(len(SPLITS)), key=lambda i: -(n * WEIGHTS[i] % 100))
    for i in ranks[: n - sum(counts)]:
        counts[i] += 1
    for i, count in enumerate(counts):
        if count == 0:
            counts[counts.index(max(counts))] -= 1
            counts[i] = 1
    allocation = (name for name, count in zip(SPLITS, counts) for _ in range(count))
    return dict(zip(ordered, allocation, strict=True))


def check_disjoint(partitions: Mapping[str, list[Image]]) -> None:
    """Reject leakage even if a saved manifest has been edited."""
    if set(partitions) != set(SPLITS) or not all(partitions.values()):
        raise ValueError("Expected four nonempty partitions")
    patients = {}
    keys, digests = set(), set()
    for split, images in partitions.items():
        for image in images:
            if patients.setdefault(image.patient_key, split) != split:
                raise ValueError("Patient shared across partitions")
            if image.image_key in keys or image.pixel_sha256 in digests:
                raise ValueError("Duplicate image in cohort")
            keys.add(image.image_key)
            digests.add(image.pixel_sha256)


def _counts(images: list[Image]) -> dict:
    return {"patients": len({im.patient_key for im in images}), "images": len(images)}


def build_cohort(
    rows: Iterable[Mapping[str, str]], *, dataset_version: str, seed: int = 42,
    checkpoint: str = DEFAULT_MODEL,
) -> tuple[dict[str, list[Image]], dict]:
    """Return private split records and a separate aggregate audit."""
    if not dataset_version.strip() or not checkpoint.strip():
        raise ValueError("Dataset version and checkpoint must be specified")
    images, excluded = _eligible(rows)
    assignments = _assign({im.patient_key for im in images}, seed)
    partitions: dict[str, list[Image]] = {name: [] for name in SPLITS}
    for image in images:
        partitions[assignments[image.patient_key]].append(image)
    check_disjoint(partitions)

    summary = {}
    for split, items in partitions.items():
        summary[split] = {
            **_counts(items),
            "fingerprint": _fingerprint([asdict(im) for im in items]),
            "groups": {
                f"ptx_{d}_tube_{t}": _counts(
                    [im for im in items if (im.pneumothorax, im.chest_tube) == (d, t)]
                )
                for d in (0, 1) for t in (0, 1)
            },
        }
    sources = TRAINING_SOURCES.get(checkpoint)
    audit = {
        "dataset": "CANDID-PTX",
        "dataset_version": dataset_version,
        "seed": seed,
        "target_patient_percent": dict(zip(SPLITS, WEIGHTS)),
        "input_rows": len(images) + sum(excluded.values()),
        "excluded_rows": dict(excluded),
        "eligible": _counts(images),
        "partitions": summary,
        "checkpoint": checkpoint,
        "training_sources": sources,
        "pretraining_overlap": "unverifiable",
        "overlap_reason": "No linked training identities or pixel hashes available",
    }
    return partitions, audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path, help="New private directory outside Git")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    for path in (args.annotations.resolve(), args.output.resolve()):
        if any((parent / ".git").exists() for parent in path.parents):
            parser.error("Keep annotations and output outside Git working trees")
    with args.annotations.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(FIELDS):
            parser.error("Expected CSV fields " + ", ".join(FIELDS))
        partitions, audit = build_cohort(
            reader, dataset_version=args.dataset_version, seed=args.seed, checkpoint=args.checkpoint
        )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for split, images in partitions.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for image in images:
                print(json.dumps(asdict(image), sort_keys=True), file=stream)
    (args.output / "audit.json").write_text(
        json.dumps(audit, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
