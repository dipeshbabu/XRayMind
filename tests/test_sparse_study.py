import json
from dataclasses import replace

import pytest
import torch

from xraymind.sparse_demo import fixture, head
from xraymind.sparse_study import study


def run(*args, **kwargs):
    return study(*args, head, steps=12, replicates=10, **kwargs)


def test_controls_budget_and_held_out_isolation():
    dev, cal, test, labels = fixture()
    report = run(dev, cal, test, labels)
    assert "private-" not in json.dumps(report, allow_nan=False)
    assert len(report["runs"]) == 9 and len(report["summary"]) == 6
    changed = {
        k: replace(v, tube=1 - v.tube, disease=1 - v.disease, mask=None) if k in test.keys else v
        for k, v in labels.items()
    }
    other = run(dev, cal, test, changed)
    for row, after in zip(report["runs"], other["runs"]):
        assert row["selected"] == after["selected"]
        assert len(row["selected"]) == len(row["random"]) == 1
        assert set(row["selected"]).isdisjoint(row["random"])
        for e, a in zip(row["evidence"], after["evidence"]):
            assert e["name"] == a["name"] and e["coefficient"] == a["coefficient"]
        for name, control in row["controls"].items():
            assert after["controls"][name]["mean_effect"] == control["mean_effect"]
            assert control["risk"]["primary"]["retained"] == 32
        if row["method"] == "channels":
            assert row["selected"] == [1]
            assert row["evidence"][0]["test_location"]["hit_rate"] == 1
            assert abs(row["controls"]["selected"]["mean_effect"]) < 0.1
            assert row["controls"]["selected"]["mean_absolute_effect"] > 0.9
            assert row["reconstruction_mae"] < 1e-5


def test_rejects_patient_overlap_and_unsupported_budgets():
    dev, cal, test, labels = fixture()
    with pytest.raises(ValueError, match="overlap"):
        run(dev, cal, replace(test, patients=dev.patients[: len(test.keys)]), labels)
    for opts in [{"seeds": (1, 1, 2)}, {"budget": 2}, {"atol": -1}]:
        with pytest.raises(ValueError):
            run(dev, cal, test, labels, **opts)
    with pytest.raises(ValueError, match="classes"):
        run(dev, cal, test, {k: replace(v, tube=0) for k, v in labels.items()})


def test_nondeterministic_readout_cannot_pass_restoration():
    counter = iter(range(100))

    def changing(x):
        return head(x) + next(counter)

    with pytest.raises(AssertionError):
        study(*fixture(), changing, steps=2)


def test_null_codes_are_ambiguous():
    dev, cal, test, labels = fixture()
    batches = [replace(x, values=torch.zeros_like(x.values)) for x in (dev, cal, test)]
    report = run(*batches, labels)
    for row in report["runs"]:
        assert all(e["name"] == "ambiguous" for e in row["evidence"])
        assert row["controls"]["selected"]["risk"]["primary"]["risk_difference"] == 0
