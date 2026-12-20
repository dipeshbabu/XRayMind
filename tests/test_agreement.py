import json
from dataclasses import replace

import numpy as np
import pytest

from xraymind.agreement import (
    Cohort, Model, agreement_features, evaluate_agreement, fit_agreement,
)


def cohort(split, *, swap=False, reverse=False):
    """Linear models with the same logits but possibly different active channels."""
    patients = {f"{split}-{i:02}": f"private-{split}-{i // 2}" for i in range(20)}
    models = []
    for m in (0, 1):
        probabilities, effects = {}, {}
        names = ["tube", "air"]
        if m and swap:
            names.reverse()
        for i, key in enumerate(patients):
            kind = i % 4
            # Both tube, both air, different, or neither. Study 0 and 2
            # have identical logits even though their mechanisms differ.
            active = ["tube", "air", "air" if m else "tube", None][kind]
            inputs = np.array([float(name == active) for name in names])
            weights = np.ones(2)
            logit = inputs @ weights
            probabilities[key] = float(1 / (1 + np.exp(-logit)))
            effects[key] = {}
            for channel, name in enumerate(names):
                ablated = inputs.copy()
                ablated[channel] = 0.
                sign = -1 if m and reverse else 1
                effects[key][name] = sign * float(logit - ablated @ weights)
        directions = {name: -1 if m and reverse else 1 for name in names}
        if not m:
            directions["only_first"] = 1
        models.append(Model(f"model-{m}", probabilities, effects, directions))
    return Cohort(split, models, patients)


def truth(data):
    return {k: int(int(k[-2:]) % 4 != 0) for k in data.patients}


def fit(**kwargs):
    cal = cohort("calibration", **kwargs)
    return fit_agreement(cohort("development", **kwargs), cal,
                         calibration_truth=truth(cal), shortcuts=["tube"])


def evaluate(artifact, data):
    groups = {key: "unknown" if int(key[-2:]) % 4 else "tube" for key in data.patients}
    return evaluate_agreement(artifact, data, truth=truth(data), groups=groups,
                              seed=5, replicates=100)


def test_known_channels_zero_vectors_and_equal_predictions():
    data = cohort("evaluation")
    values = agreement_features(fit(), data)
    assert values["evaluation-00"]["shared_shortcut"] == 1
    assert values["evaluation-01"]["shared_shortcut"] == 0
    assert values["evaluation-02"]["concept_disagreement"] == 1
    assert values["evaluation-02"]["shared_shortcut"] == 0
    assert all(row["prediction_disagreement"] == 0. for row in values.values())
    assert values["evaluation-03"]["zero_vector_fraction"] == 1
    assert values["evaluation-03"]["concept_disagreement"] == 0
    data.models[0].effects["evaluation-03"]["tube"] = 1.
    row = agreement_features(fit(), data)["evaluation-03"]
    assert row["concept_disagreement"] == .5 and row["shared_shortcut"] == 0


def test_channel_permutation_sign_and_study_order_do_not_change_results():
    original = evaluate(fit(), cohort("evaluation"))
    params = dict(swap=True, reverse=True)
    other = cohort("evaluation", **params)
    other.models.reverse()
    other = replace(other, patients=dict(reversed(list(other.patients.items()))))
    assert evaluate(fit(**params), other) == original


def test_paired_risk_group_counts_and_privacy():
    result = evaluate(fit(), cohort("evaluation"))
    assert result["patients"] == 10
    assert result["unsupported"] == ["only_first"]
    assert result["primary"]["retained"] == 16
    assert result["primary"]["coverage"] == .8
    assert result["primary"]["risk_difference"] == pytest.approx(-3 / 16)
    assert len(result["primary"]["ci95"]) == 2
    assert result == evaluate(fit(), cohort("evaluation"))
    assert "private-" not in json.dumps(result, allow_nan=False)
    for method in result["methods"].values():
        assert sum(group["retained"] for group in method["groups"].values()) == 16


def test_scaling_is_development_only():
    cal = cohort("calibration")
    for model in cal.models:
        for values in model.effects.values():
            values["air"] *= 100
    altered = fit_agreement(cohort("development"), cal,
                            calibration_truth=truth(cal), shortcuts=["tube"])
    np.testing.assert_array_equal(altered.scales, fit().scales)


def test_reject_padded_patient_alias():
    dev, cal = cohort("development"), cohort("calibration")
    cal.patients["calibration-00"] = dev.patients["development-00"] + " "
    with pytest.raises(ValueError, match="patient"):
        fit_agreement(dev, cal, calibration_truth={}, shortcuts=["tube"])


def test_reject_patient_leakage():
    dev, cal = cohort("development"), cohort("calibration")
    cal.patients["calibration-00"] = dev.patients["development-00"]
    with pytest.raises(ValueError, match="Overlapping"):
        fit_agreement(dev, cal, calibration_truth=truth(cal), shortcuts=["tube"])
    data = cohort("evaluation")
    data.patients["evaluation-00"] = dev.patients["development-00"]
    with pytest.raises(ValueError, match="untouched"):
        evaluate(fit(), data)
    with pytest.raises(ValueError, match="evaluation"):
        evaluate(fit(), cohort("calibration"))


def test_unsupported_concept_and_missing_study():
    cal = cohort("calibration")
    with pytest.raises(ValueError, match="shared"):
        fit_agreement(cohort("development"), cal, calibration_truth=truth(cal),
                      shortcuts=["only_first"])
    data = cohort("evaluation")
    del data.models[0].effects["evaluation-00"]["tube"]
    with pytest.raises(ValueError, match="validated"):
        evaluate(fit(), data)
    del data.models[0].effects["evaluation-00"]
    with pytest.raises(ValueError, match="Unmatched"):
        evaluate(fit(), data)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 2.0])
def test_probability_guard(bad):
    data = cohort("evaluation")
    data.models[1].probabilities["evaluation-00"] = bad
    with pytest.raises(ValueError, match="finite"):
        evaluate(fit(), data)
