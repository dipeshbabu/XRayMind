import json
import tracemalloc
from dataclasses import replace

import pytest
import torch
from torch import nn

from xraymind.external import Dataset, Exam, Pipeline, validate_external


class Scorer(nn.Module):
    target = "Pneumothorax"

    def __init__(self, weight, preprocessing):
        super().__init__()
        self.preprocessing = preprocessing
        self.classifier = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.classifier.weight.fill_(weight)

    def forward(self, images):
        p = self.classifier(images).sigmoid().flatten()
        risk = 1 - (2 * p - 1).abs()
        return torch.stack([p, risk, p], dim=1)


def setup_study():
    models = [
        Pipeline("original", Scorer(1, "raw").eval(), "classifier", "raw",
                 lambda x: x, .5),
        Pipeline("second", Scorer(-1, "half").eval(), "classifier", "half",
                 lambda x: x / 2, .5),
    ]
    data = []
    for name in ("internal", "external"):
        exams = [
            Exam(f"secret-{name}-{i}", f"person-{name}-{i//2}", "AP",
                 torch.tensor([float(i - 4)]), "yes" if i >= 4 else "no",
                 None if name == "external" else i % 2)
            for i in range(10)
        ]
        exams.extend([replace(exams[0], key=name+"x", label="?"),
                      replace(exams[0], key=name+"y", view="LAT")])
        data.append(Dataset(name, "v1", "synthetic", Scorer.target,
                            {"yes": 1, "no": 0, "?": None}, exams, {"original": "excluded"}))
    return models, data


def run(models, data):
    return validate_external(models, data, reserved_patients=["dev"], batch_size=4,
                             seed=7, replicates=50)


def test_four_cells_and_intervals():
    models, data = setup_study()
    report = run(models, data)
    encoded = json.dumps(report, allow_nan=False)
    assert "secret-" not in encoded and "person-" not in encoded
    assert len(report["cells"]) == 4
    for values in report["risk_contrasts"].values():
        assert values["checkpoint_change_original"] > 0
        assert values["difference_in_differences"] == 0
    assert report["config"]["datasets"][1]["overlap"]["second"] == "unknown"
    for d in report["config"]["datasets"]:
        assert d["exclusions"] == {"view": 1, "uncertain_label": 1}
    for cell in report["cells"]:
        result = cell["result"]
        assert result["cohort"]["patients"] == 5
        assert result["cohort"]["exams"] == 10
        assert result["cohort"]["errors"] == (0 if cell["checkpoint"] == "original" else 9)
        assert cell["cost"]["classifier_forwards"] == 3
        assert cell["cost"]["peak_python_bytes"] > 0
        for method in result["methods"].values():
            assert len(method["curve"]) == 10 and method["retained"] == 8
            assert len(method["risk_ci95"]) == 2
            if cell["dataset"] == "external":
                assert result["cohort"]["tube_unknown"] == 10
                assert method["subgroups"]["ptx_0_tube_0"]["exams"] == 0
                assert method["subgroups"]["ptx_1_tube_unknown"]["exams"] == 6


@pytest.mark.parametrize("problem", ["label", "transform", "patient", "checkpoint", "target"])
def test_protocol_mismatches(problem):
    m, d = setup_study()
    if problem == "label":
        d[1] = replace(d[1], labels={"true": 1, "false": 0})
    elif problem == "transform":
        m[0] = replace(m[0], preprocessing="half")
    elif problem == "patient":
        d[1].exams[0] = replace(d[1].exams[0], patient=d[0].exams[0].patient)
    elif problem == "checkpoint":
        m[1] = replace(m[0], name="copy")
    else:
        d[1] = replace(d[1], target="Effusion")
    with pytest.raises(ValueError):
        run(m, d)


def test_boolean_tube_annotations_keep_unknowns_separate():
    models, data = setup_study()
    data[1].exams[0] = replace(data[1].exams[0], tube=False)
    result = run(models, data)["cells"][2]["result"]
    assert result["cohort"]["tube_unknown"] == 9
    assert result["methods"]["baseline"]["subgroups"]["ptx_0_tube_0"]["exams"] == 1


def test_reject_ambiguous_reserved_patient_keys():
    models, data = setup_study()
    patient = data[0].exams[0].patient
    for reserved in (patient, [patient + " "], [None]):
        with pytest.raises(ValueError, match="patient"):
            validate_external(models, data, reserved_patients=reserved)


def test_mutating_model_and_hook_cleanup():
    m, d = setup_study()
    m[0].module.register_buffer("counter", torch.zeros(1))
    def mutate(model, args):
        model.counter.add_(1)

    m[0].module.register_forward_pre_hook(mutate)
    with pytest.raises(ValueError, match="changed"):
        run(m, d)
    assert not m[0].module.classifier._forward_hooks
    assert not tracemalloc.is_tracing()
