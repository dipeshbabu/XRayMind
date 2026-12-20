"""Offline donor protocol checks. No radiographs or weights required."""
from dataclasses import asdict, replace
import json

import pytest

from xraymind.cohorts import Image, _fingerprint, build_cohort
from xraymind.donors import Observable, prospective, retrospective


def image(i, disease=1, tube=1, view="AP", patient=None):
    return Image(patient or f"private-{i}", f"scan-{i:02d}", f"{i:064x}", view, disease, tube)


@pytest.fixture
def data():
    return {
        "development": [image(10)], "calibration": [image(11)],
        "donor": [image(1), image(2, patient="private-1"), image(3, tube=0),
                  image(4, disease=0), image(5, view="PA")],
        "test": [image(12), image(13, tube=0)],
    }


def options(data, draws=2):
    return dict(split="test", seed=72, draws=draws,
                donor_fingerprint=_fingerprint([asdict(im) for im in data["donor"]]))


def test_matched_arms_and_scarcity(data):
    result = retrospective(data, **options(data))
    assert {(m.query, m.arm) for m in result.matches} == {
        (i, arm) for i in (0, 1) for arm in ("same", "opposite")
    }
    for match in result.matches:
        assert match.eligible_patients == len(match.donors) == 1
        assert match.reason == "insufficient_patients"
        donor = data["donor"][match.donors[0]]
        query = data["test"][match.query]
        assert donor.view == query.view
        assert donor.pneumothorax == query.pneumothorax
        assert (query.chest_tube == donor.chest_tube) == (match.arm == "same")
        assert donor.patient_key != query.patient_key
    assert result.summary["same"]["effective_patients"] == 2
    assert result.summary["opposite"]["missing_draws"] == 2


def test_no_fallback_for_empty_arm(data):
    data["test"] = [image(12, view="PA")]
    result = retrospective(data, **options(data, 1))
    same, opposite = result.matches
    assert same.reason is None and same.donors == (4,)
    assert opposite.reason == "empty_stratum" and opposite.donors == ()
    assert result.summary["opposite"]["effective_patients"] == 0


def test_prospective_invariant_to_label_removal_and_permutation(data):
    opts = options(data, 3)
    reference = prospective(data, **opts)
    data["test"] = [replace(im, chest_tube=1-im.chest_tube, pneumothorax=0)
                    for im in data["test"]]
    assert prospective(data, **opts) == reference
    data["test"] = [Observable.from_image(im) for im in data["test"]]
    assert prospective(data, **opts) == reference
    with pytest.raises(ValueError, match="binary"):
        retrospective(data, **opts)
    for row in reference.matches:
        assert len({data["donor"][i].patient_key for i in row.donors}) == 3
        assert all(data["donor"][i].view == "AP" for i in row.donors)
    assert reference.summary["view"]["matches"] == 6
    assert reference.summary["view"]["effective_patients"] == 3


def test_determinism_and_privacy(data):
    opts = options(data)
    result = prospective(data, **opts)
    data["test"].reverse()
    data["donor"].reverse()
    assert prospective(data, **opts) == result
    assert any(prospective(data, **dict(opts, seed=i)).matches != result.matches
               for i in range(8))
    encoded = json.dumps(asdict(result))
    assert "private-" not in encoded and "scan-" not in encoded
    assert all(im.pixel_sha256 not in encoded for rows in data.values() for im in rows)


@pytest.mark.parametrize("field", ["patient_key", "pixel_sha256", "image_key"])
def test_cross_split_leakage_rejected(data, field):
    opts = options(data)
    data["test"][0] = replace(data["test"][0], **{field: getattr(data["donor"][0], field)})
    for fn in (prospective, retrospective):
        with pytest.raises(ValueError, match="shared|Duplicate"):
            fn(data, **opts)


def test_frozen_donor_pool_and_bad_requests(data):
    opts = options(data)
    for override in [{"draws": 0}, {"split": "donor"}, {"split": "other"}, {"draws": True}]:
        with pytest.raises(ValueError):
            prospective(data, **dict(opts, **override))
    data["donor"][2], data["development"][0] = data["development"][0], data["donor"][2]
    with pytest.raises(ValueError, match="frozen"):
        prospective(data, **opts)


def test_cohort_audit_integration():
    rows = [{key: str(value) for key, value in asdict(image(i)).items()} for i in range(50)]
    partitions, audit = build_cohort(rows, dataset_version="synthetic", seed=1)
    result = prospective(partitions, split="calibration", draws=3, seed=7,
                         donor_fingerprint=audit["partitions"]["donor"]["fingerprint"])
    assert result.summary["view"]["matches"] == 15
