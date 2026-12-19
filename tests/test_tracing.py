import json
import random
from collections import OrderedDict

import pytest
import torch
from torch import nn

from xraymind.densenet_adapter import DenseNetAdapter, LAYERS
from xraymind.tracing import trace_layers

BLOCK = "features.denseblock2"
NORM = "features.norm5"


class KnownNet(nn.Module):
    pathologies = ("Other", "Pneumothorax")

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(OrderedDict(
            (name.split(".")[1], nn.Identity()) for name in LAYERS[:-1]
        ))
        self.classifier = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0., 0., 0., 0.], [2., 1., 0., 0.]]))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        h = self.features(x)
        return self.classifier(h.flatten(2).mean(2) if h.ndim == 4 else h).sigmoid()


@pytest.fixture
def adapter():
    return DenseNetAdapter(KnownNet().eval())


def args():
    x = torch.tensor([[3., 2., 1., 8.], [-1., 4., 0., 0.]])
    return dict(images=x, channels={BLOCK: [0]}, same=[x.clone()],
                opposite=[x * 0, x * 2], groups=["A", "B"])


def rows(report, **filters):
    return [r for r in report if all(r[k] == v for k, v in filters.items())]


@pytest.mark.parametrize("spatial", [True, False])
def test_sign_controls_restoration_and_cost(adapter, spatial):
    data = args()
    data["channels"][NORM] = [3]
    if spatial:
        def expand(x):
            return x[:, :, None, None].expand(-1, -1, 2, 2)
        data["images"] = expand(data["images"])
        for key in ("same", "opposite"):
            data[key] = [expand(x) for x in data[key]]
    original = data["images"].clone()
    result = trace_layers(adapter, **data)
    json.dumps(result, allow_nan=False)
    torch.testing.assert_close(data["images"], original)
    assert result["forwards_per_example"] == adapter.model.calls == 2 * (1 + 4 + 5 * 3 * 2)
    records = result["records"]
    assert all(r["restoration_error"] == 0 for r in records)
    assert all(r["effect"] == 0 for r in records if r["arm"] in ("self", "same"))
    selected = rows(records, layer=BLOCK, control="selected")
    assert [r["effect"] for r in rows(selected, arm="opposite")] == [6, -2, -6, 2]
    assert [r["effect"] for r in rows(selected, arm="ablation")] == [6, -2]
    assert all(r["effect"] == 0 for r in rows(records, layer=NORM, control="selected"))
    for r in rows(records, control="random"):
        assert len(r["channels"]) == 1
        assert data["channels"][r["layer"]][0] not in r["channels"]
    assert all(not m._forward_hooks for m in adapter.model.modules())


def test_group_counts_and_spreads(adapter):
    data = args()
    data["groups"] = ["A", "A"]
    state = random.getstate()
    result = trace_layers(adapter, **data)
    assert trace_layers(adapter, **data) == result
    assert random.getstate() == state
    report = rows(result["summary"], arm="opposite", group="A")
    selected, = rows(report, control="selected")
    assert selected["queries"] == 2 and selected["observations"] == 4
    assert selected["mean_donor_sd"] == 4 and selected["mean_seed_sd"] is None
    controls, = rows(report, control="random")
    assert controls["observations"] == 8
    assert controls["mean_seed_sd"] == 1.5
    ablated, = rows(result["summary"], arm="ablation", control="selected")
    assert ablated["selected_minus_random"] == 0.5
    assert rows(result["summary"], arm="same")[0]["mean_donor_sd"] is None


@pytest.mark.parametrize("changes", [
    {"channels": {BLOCK: [0, 1, 2]}}, {"channels": {BLOCK: [0, 0]}},
    {"channels": {"classifier": [0]}}, {"groups": ["A"]}, {"same": []},
    {"seeds": [0, 0]}, {"opposite": [torch.ones(1, 4)]}, {"rtol": float("inf")},
])
def test_invalid_controls(adapter, changes):
    with pytest.raises(ValueError):
        trace_layers(adapter, **(args() | changes))
    assert all(not m._forward_hooks for m in adapter.model.modules())


def test_restoration_failure_removes_hooks(adapter):
    # Fail specifically on the first restoration forward, after the self patch.
    def drift(module, inputs, output):
        if adapter.model.calls == 4:
            return output + 1

    with adapter.model.classifier.register_forward_hook(drift):
        with pytest.raises(AssertionError):
            trace_layers(adapter, **args())
    assert all(not m._forward_hooks for m in adapter.model.modules())
