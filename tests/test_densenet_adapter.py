import json
import os
from collections import OrderedDict
from unittest.mock import patch

import pytest
import torch
from torch import nn

from xraymind.densenet_adapter import CHECKPOINT, LAYERS, DenseNetAdapter


class StandIn(nn.Module):
    pathologies = ("Other", "Pneumothorax")

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(OrderedDict(
            (name.split(".")[1], nn.Identity()) for name in LAYERS[:-1]
        ))
        self.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[1., 0.], [2., -3.]]))

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3))).sigmoid()


def batch():
    return torch.tensor([[2., 1.], [0., 2.]])[:, :, None, None]


def test_inventory_and_raw_logits():
    adapter = DenseNetAdapter(StandIn().eval())
    result = adapter.inspect(batch())
    assert result.calls == dict.fromkeys(LAYERS, 1)
    assert result.shapes["classifier"] == (2, 2)
    assert all(result.shapes[layer] == (2, 2, 1, 1) for layer in LAYERS[:-1])
    torch.testing.assert_close(result.logits[:, 1], torch.tensor([1., -6.]))
    torch.testing.assert_close(result.predictions, result.logits.sigmoid())


def test_patching_and_prediction_parity():
    adapter = DenseNetAdapter(StandIn().eval())
    x = batch()
    before = adapter.inspect(x)
    opts = dict(layer="features.denseblock3", channels=[1], pathology="Pneumothorax")
    torch.testing.assert_close(adapter.patch(x, x, **opts).effect, torch.zeros(2))
    result = adapter.patch(x, x.flip(0), **opts)
    torch.testing.assert_close(result.effect, torch.tensor([3., -3.]))
    torch.testing.assert_close(adapter.inspect(x).predictions, before.predictions)


def test_invalid_targets():
    model = StandIn().eval()
    adapter = DenseNetAdapter(model)
    with pytest.raises(ValueError, match="pathology"):
        adapter.target("Unknown")
    for name in ["classifier", "unknown"]:
        with pytest.raises(ValueError, match="layer"):
            adapter.patch(batch(), batch(), layer=name, channels=[0], pathology="Other")
    model.features.transition1 = model.features.denseblock1
    with pytest.raises(ValueError, match="Aliased"):
        DenseNetAdapter(model)


@pytest.mark.parametrize("failure", ["reused", "exception", "missing"])
def test_cleanup(failure):
    model = StandIn().eval()
    adapter = DenseNetAdapter(model)

    def broken(x):
        model.features.denseblock1(x)
        if failure == "reused":
            return model.features(x)
        if failure == "exception":
            raise RuntimeError("interrupted")
        return x

    with patch.object(model, "forward", broken):
        with pytest.raises((ValueError, RuntimeError), match="Reused|interrupted|Unused"):
            adapter.inspect(batch())
    assert all(not module._forward_hooks for module in model.modules())
    adapter.inspect(batch())


@pytest.mark.skipif(os.getenv("XRAYMIND_REAL_CHECKPOINT") != "1",
                    reason="Opt in to downloading DenseNet weights")
def test_real_checkpoint():
    import numpy as np
    from xraymind.model_loader import load_model
    from xraymind.preprocessing import prepare_xray_tensor

    cache = load_model.cache_info()
    adapter = DenseNetAdapter.load()
    assert adapter.model.weights == CHECKPOINT
    image = np.arange(224 * 224, dtype=np.uint8).reshape(224, 224)
    x = prepare_xray_tensor(image)
    tol = dict(atol=1e-6, rtol=1e-5)
    before = adapter.inspect(x, **tol)
    opts = dict(layer="features.denseblock3", channels=[0], pathology="Pneumothorax")
    same = adapter.patch(x, x, **opts)
    torch.testing.assert_close(same.effect, torch.zeros_like(same.effect), **tol)
    result = adapter.patch(x, x.flip(-1), **opts)
    torch.testing.assert_close(result.baseline, before.logits[:, adapter.target("Pneumothorax")], **tol)
    assert torch.isfinite(result.patched).all()
    after = adapter.inspect(x, **tol)
    torch.testing.assert_close(after.predictions, before.predictions, **tol)
    assert load_model.cache_info() == cache
    print(json.dumps({**adapter.provenance(), **tol, "shapes": before.shapes,
                      "calls": before.calls, "preprocessing": "prepare_xray_tensor, uint8, 224"}))
