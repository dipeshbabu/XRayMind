import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from xraymind.failure import (
    Effects, Inputs, fit_failure_models, predict_failures, prospective_effects, score_oracle,
)


def data(seed=1):
    p = np.array([0., .2, .8, 1., .6, .3, .1, .9] * 3)
    rng = np.random.default_rng(seed)
    rows = [{"block": [] if i == 0 else [[0., 0.], [i % 2, .3]]}
            for i in range(len(p))]
    protocol = dict(layers={"block": [[0], [1]]}, draws=2, mode="prospective",
                    donor_fingerprint="frozen", seed=0)
    return Inputs(p, rng.normal(size=(len(p), 4)), Effects(protocol, rows),
                  rng.random(len(p)), np.column_stack((p, 1-p)))


def fit(dev=None, cal=None, **kwargs):
    labels = np.array([0, 1, 0, 1, 0, 0, 0, 1] * 3)
    options = dict(development_truth=labels, calibration_truth=labels,
                   development_patients=[f"dev-{i//2}" for i in range(24)],
                   calibration_patients=[f"cal-{i//2}" for i in range(24)], threshold=.6)
    options.update(kwargs)
    return fit_failure_models(dev or data(1), cal or data(2), **options)


def test_roundtrip_and_equal_budget():
    artifact = fit()
    saved = json.dumps(artifact, allow_nan=False)
    assert "dev-" not in saved
    result = predict_failures(json.loads(saved), data(3))
    assert result == predict_failures(fit(), data(3))
    assert result["probabilities"] == data(3).probabilities.tolist()
    assert result["threshold"] == .6
    assert set(result["scores"]) == {
        "baseline", "augmented", "embedding", "margin", "entropy", "predicted_tube",
        "disagreement", "without_relative_reliance", "without_layerwise",
        "without_donor_sensitivity",
    }
    for name, scores in result["scores"].items():
        assert len(scores) == 24 and all(0 <= s <= 1 for s in scores)
        if name.startswith("without_"):
            diff = set(artifact["columns"]["augmented"]) - set(artifact["columns"][name])
            assert diff == {name[8:]}
    assert artifact["models"]["margin"]["mean"][0] == pytest.approx(
        np.abs(data().probabilities - .6).mean())


def test_calibration_cannot_change_base_fit():
    a, b = fit(), fit(calibration_truth=np.array([0, 0, 1, 0] * 6))
    for name, params in a["models"].items():
        for field in ("mean", "scale", "linear"):
            assert params[field] == b["models"][name][field]
    assert a["models"]["baseline"]["calibration"] != b["models"]["baseline"]["calibration"]


def test_zero_effects_missing_donors_and_optional_blocks():
    d = replace(data(), ensemble=None, predicted_tube=None)
    d.effects.rows[:] = [{"block": []} if i % 2 else {"block": [[0., 0.]]} for i in range(24)]
    artifact = fit(d, d)
    scores = predict_failures(artifact, d)["scores"]
    assert "disagreement" not in scores and "predicted_tube" not in scores
    assert np.isfinite(scores["augmented"]).all()
    assert artifact["models"]["augmented"]["mean"][-2:] == [0., 1.]


def test_oracle_is_separate():
    tube = np.array([0, 1, 1, 0] * 6)
    artifact = fit(oracle_tubes=(tube, tube))
    assert predict_failures(artifact, data(3)) == predict_failures(fit(), data(3))
    assert len(score_oracle(artifact, tube)) == len(tube)
    assert "oracle" not in predict_failures(artifact, data(3))["scores"]


@pytest.mark.parametrize("bad", ["dev-0 ", "", None])
def test_invalid_patient_keys_cannot_hide_overlap(bad):
    with pytest.raises(ValueError, match="disjoint"):
        fit(calibration_patients=[bad] * 24)


def test_split_and_schema_guards():
    with pytest.raises(ValueError, match="disjoint"):
        fit(calibration_patients=["dev-0"] * 24)
    with pytest.raises(ValueError, match="correct"):
        fit(development_truth=(data().probabilities >= .6))
    with pytest.raises(ValueError, match="schema"):
        fit(cal=replace(data(), ensemble=None))
    dev = data()
    artifact = fit(dev)
    dev.effects.protocol["donor_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="schema"):
        predict_failures(artifact, dev)
    dev.effects.protocol["mode"] = "retrospective"
    with pytest.raises(ValueError, match="prospective"):
        predict_failures(artifact, dev)


class Stub:
    def patch(self, x, d, *, channels, **kw):
        return SimpleNamespace(effect=(x - d)[:, channels[0]])


def test_prospective_label_invariance_and_missing_pairs():
    matches = [SimpleNamespace(query=i, arm="view", donors=() if i == 0 else (0, 1))
               for i in range(24)]
    manifest = SimpleNamespace(mode="prospective", matches=matches, draws=2,
                               donor_fingerprint="frozen", seed=0)
    def build(seed):
        d = data(seed)
        effects = prospective_effects(Stub(), manifest, d.embeddings, np.zeros((2, 4)),
                                      tube_channels={"block": [0]}, pathology_channels={"block": [1]})
        assert effects.rows[0]["block"] == []
        return replace(d, effects=effects)

    artifact = fit(build(1), build(2))
    expected = predict_failures(artifact, build(3))
    for hidden in (np.arange(24) % 2, 1 - np.arange(24) % 2, None):
        manifest.hidden_truth = hidden
        manifest.annotated_tubes = hidden
        assert expected == predict_failures(artifact, build(3))
    manifest.mode = "retrospective"
    with pytest.raises(ValueError, match="prospective"):
        build(3)


def test_planted_intervention_signal():
    # A constant pathology prediction is wrong exactly when the first
    # channel responds strongly. No baseline input separates these cases.
    def planted():
        batch = data()
        rows = [{"block": [[i % 2, 1.], [i % 2, 1.]]} for i in range(24)]
        return Inputs(np.full(24, .8), np.zeros((24, 1)), Effects(batch.effects.protocol, rows))

    labels = 1 - np.arange(24) % 2
    model = fit(planted(), planted(), development_truth=labels, calibration_truth=labels)
    scores = predict_failures(model, planted())["scores"]
    assert len(set(scores["baseline"])) == 1
    assert min(scores["augmented"][1::2]) > max(scores["augmented"][::2])
