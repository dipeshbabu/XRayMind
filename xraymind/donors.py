"""Seeded patient-level reference sampling for paired activation studies."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from .cohorts import Image, _fingerprint, check_disjoint


@dataclass(frozen=True)
class Observable:
    """Fields available without either evaluated label."""

    patient_key: str
    image_key: str
    pixel_sha256: str
    view: str

    @classmethod
    def from_image(cls, image: Image | Observable) -> Observable:
        return cls(image.patient_key, image.image_key, image.pixel_sha256, image.view)


@dataclass(frozen=True)
class Match:
    """Offsets refer to the query and donor splits sorted by image_key."""

    query: int
    arm: str
    eligible_patients: int
    donors: tuple[int, ...]
    reason: str | None


@dataclass(frozen=True)
class PairManifest:
    mode: str
    split: str
    seed: int
    draws: int
    donor_fingerprint: str
    query_fingerprint: str
    matches: tuple[Match, ...]
    summary: dict


def _validate_labels(image: Image) -> None:
    if not isinstance(image, Image) or any(
        label not in (0, 1) for label in (image.pneumothorax, image.chest_tube)
    ):
        raise ValueError("Labeled images with binary disease and tube status required")


def prospective(partitions: Mapping[str, Sequence[Observable | Image]], *,
                split: str, donor_fingerprint: str, seed: int, draws: int) -> PairManifest:
    """Match on view only, without reading evaluated disease or tube labels."""
    return _sample(partitions, split, donor_fingerprint, seed, draws, retrospective_mode=False)


def retrospective(partitions: Mapping[str, Sequence[Image]], *,
                  split: str, donor_fingerprint: str, seed: int, draws: int) -> PairManifest:
    """Match disease and view for separate same-tube and opposite-tube arms."""
    return _sample(partitions, split, donor_fingerprint, seed, draws, retrospective_mode=True)


def _sample(partitions, split, donor_fingerprint, seed, draws, *, retrospective_mode):
    if split not in ("development", "calibration", "test"):
        raise ValueError("Query a non-donor split only")
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("Supply an integer seed and positive integer draws")

    # Validate all four splits before selection, including duplicate pixels.
    # Never accept an arbitrary list of references in lieu of the frozen pool.
    check_disjoint(partitions)
    pool = sorted(partitions["donor"], key=lambda im: im.image_key)
    if _fingerprint([asdict(im) for im in pool]) != donor_fingerprint:
        raise ValueError("Donor pool differs from the frozen cohort audit")
    queries = sorted(partitions[split], key=lambda im: im.image_key)
    if not retrospective_mode:
        queries = [Observable.from_image(im) for im in queries]
    if any(im.view not in ("AP", "PA") for batch in (queries, pool) for im in batch):
        raise ValueError("Expected normalized AP or PA views")

    # Sample patients first, so a patient with many scans gets no extra weight.
    strata = defaultdict(lambda: defaultdict(list))
    for offset, im in enumerate(pool):
        if retrospective_mode:
            _validate_labels(im)
            key = (im.view, im.pneumothorax, im.chest_tube)
        else:
            key = (im.view,)
        strata[key][im.patient_key].append(offset)
    patients = {key: tuple(group) for key, group in strata.items()}

    mode = "retrospective" if retrospective_mode else "prospective"
    matches = []
    counts = defaultdict(Counter)
    usage = defaultdict(Counter)
    for offset, query in enumerate(queries):
        if retrospective_mode:
            _validate_labels(query)
            base = (query.view, query.pneumothorax)
            arms = {"same": (*base, query.chest_tube),
                    "opposite": (*base, 1 - query.chest_tube)}
        else:
            arms = {"view": (query.view,)}
        for arm, key in arms.items():
            candidates = patients.get(key, ())
            rng = random.Random(_fingerprint([seed, mode, arm, query.image_key]))
            chosen = rng.sample(candidates, min(draws, len(candidates)))
            picks = tuple(rng.choice(strata[key][p]) for p in chosen)
            reason = None
            if not picks:
                reason = "empty_stratum"
            elif len(picks) < draws:
                reason = "insufficient_patients"
            matches.append(Match(offset, arm, len(candidates), picks, reason))
            counts[arm][reason or "complete"] += 1
            usage[arm].update(chosen)

    summary = {}
    for arm, statuses in counts.items():
        freq = usage[arm]
        total = sum(freq.values())
        summary[arm] = {
            "queries": len(queries),
            "matches": total,
            "missing_draws": draws * len(queries) - total,
            "outcomes": dict(statuses),
            "unique_patients": len(freq),
            "effective_patients": total ** 2 / sum(n ** 2 for n in freq.values()) if total else 0,
        }
    return PairManifest(mode, split, seed, draws, donor_fingerprint,
                        _fingerprint([asdict(im) for im in queries]), tuple(matches), summary)
