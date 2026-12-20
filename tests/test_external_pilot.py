import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from xraymind.failure import _score, _train

path = Path(__file__).parents[1] / "scripts" / "external_pilot.py"
spec = importlib.util.spec_from_file_location("external_pilot", path)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_aggregate_matches_retained_cohorts():
    report = json.loads((path.parents[1] / "docs/external_pilot.json").read_text())
    assert len(report["cells"]) == 4
    for cell in report["cells"]:
        result = cell["result"]
        cohort = result["cohort"]
        assert cohort["tube_unknown"] == cohort["exams"]
        assert cohort["errors"] == cohort["false_negative"] + cohort["false_positive"]
        for row in result["methods"].values():
            assert len(row["curve"]) == cohort["exams"]
            assert row["retained"] == (4 * cohort["exams"] + 4) // 5
            assert abs(row["risk"] - row["errors"] / row["retained"]) < 1e-10


class Tiny(nn.Module):
    pathologies = ["Pneumothorax"]

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(8, 1, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))

    def forward(self, x):
        return self.classifier(x).sigmoid()


def test_pilot_frozen_ranks_and_ablation(monkeypatch):
    monkeypatch.setattr(pilot, "transform", lambda x: x)
    model = pilot.Scorer(Tiny()).eval()
    x = torch.randn(24, 8, generator=torch.Generator().manual_seed(9))
    p = model.model(x)[:, 0].detach()
    truth = (p >= 0.5) ^ (torch.arange(24) % 3 == 1)
    rows = [SimpleNamespace(image=image, label=int(y)) for image, y in zip(x, truth)]
    model.calibrate(rows[:16], rows[16:])
    outputs = model(x)
    torch.testing.assert_close(outputs[:, 0].float(), p)
    design = model.features(x).detach().double().numpy()
    torch.testing.assert_close(torch.tensor(design[:, 2]).float(), 2 * x[:, 0])
    errors = ((p >= 0.5) != truth).int().numpy()
    for column, width in enumerate([2, 4], 1):
        params = _train(design[:16, :width], errors[:16], design[16:, :width], errors[16:], 42, 1.0)
        expected = _score(design[:, :width], params)
        torch.testing.assert_close(outputs[:, column], torch.tensor(expected, dtype=torch.float64))
    assert not model.model.classifier._forward_pre_hooks
