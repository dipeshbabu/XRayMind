import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from xraymind.activations import export_activations
from xraymind.densenet_adapter import DenseNetAdapter
from xraymind.probes import Annotation, align_mask, discover, selected_channels


class Net(nn.Module):
    pathologies = ("Other", "Pneumothorax")

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential()
        for i in range(1, 5):
            self.features.add_module(f"denseblock{i}", nn.Identity())
            if i < 4:
                self.features.add_module(f"transition{i}", nn.Identity())
        self.features.add_module("norm5", nn.Identity())
        self.classifier = nn.Linear(3, 2)

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


LAYERS = ["features.denseblock1", "features.norm5"]


def fixture(tmp_path, mode="spatial"):
    rows, annotations = [], {}
    for i in range(24):
        key = hashlib.sha256(str(i).encode()).hexdigest()
        x = torch.zeros(3, 3, 3)
        x[1, 1, 2] = 9 * (i % 2)
        mask = np.zeros((3, 6), dtype=bool)
        mask[1, 4] = True
        split = "development" if i < 16 else "test"
        annotations[key] = Annotation(f"private-{i}", split, i % 2, mask if i != 23 else None)
        rows.append((key, x))
    path = export_activations(DenseNetAdapter(Net().eval()), rows, tmp_path / "out",
                              layers=LAYERS, preprocessing="test", mode=mode, shard_size=5)
    return path, annotations


def run(path, annotations):
    return discover(path, annotations, target="pneumothorax", k=1, seeds=(0, 9, 17))


def test_probe_export_and_known_region(tmp_path):
    path, annotations = fixture(tmp_path)
    report = run(path, annotations)
    assert report == run(path, annotations)
    assert selected_channels(report) == {layer: [1] for layer in LAYERS}
    assert "private-" not in json.dumps(report, allow_nan=False)
    for layer in report["layers"].values():
        assert layer["selected"] == {"auroc": 1., "auprc": 1.}
        assert layer["class_counts"] == {"development": [8, 8], "test": [4, 4]}
        assert layer["features"][0]["coefficient"] > 0
        assert len(layer["features"][0]["bootstrap_coefficients"]) == 3
        for control in layer["controls"]:
            for name in ["random", "shuffled"]:
                assert len(control[name]["channels"]) == 1
                assert 0 <= control[name]["auroc"] <= 1
        assert layer["localization"] == dict(positives=4, annotated=3, eligible=3,
                                               hits=3, hit_rate=1., reason=None)


def test_held_out_labels_cannot_select_features(tmp_path):
    path, annotations = fixture(tmp_path, mode="pooled")
    baseline = run(path, annotations)
    changed = {k: replace(a, label=0) if a.split == "test" else a for k, a in annotations.items()}
    report = run(path, changed)
    for name, row in report["layers"].items():
        assert row["features"] == baseline["layers"][name]["features"]
        assert row["selected"] == dict(auroc=None, auprc=None, reason="single_class_test")
        assert row["localization"]["reason"] == "pooled"
        assert row["controls"][0]["shuffled"]["auprc"] is None


def test_patient_and_key_guards(tmp_path):
    path, annotations = fixture(tmp_path)
    key = next(iter(annotations))
    annotations[key] = replace(annotations[key], patient="private-23 ")
    with pytest.raises(ValueError, match="patient"):
        run(path, annotations)
    annotations[key] = replace(annotations[key], patient="private-23")
    with pytest.raises(ValueError, match="leakage"):
        run(path, annotations)
    del annotations[key]
    with pytest.raises(ValueError, match="annotation"):
        run(path, annotations)


def test_reject_reordered_manifest_before_pairing_labels(tmp_path):
    path, annotations = fixture(tmp_path)
    document = json.loads(path.read_text())
    document["shards"][0]["keys"].reverse()
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="manifest"):
        run(path, annotations)


def test_reject_corrupt_shard(tmp_path):
    path, annotations = fixture(tmp_path)
    (path.parent / "part-000000.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="shard"):
        run(path, annotations)


def test_mask_crop_resize_and_empty_region(tmp_path):
    mask = np.zeros((8, 6))
    mask[2, 3] = 1
    assert np.argwhere(align_mask(mask, (3, 3))).tolist() == [[0, 1]]
    path, annotations = fixture(tmp_path)
    missing = {k: replace(a, mask=np.zeros((3, 6))) for k, a in annotations.items()}
    loc = run(path, missing)["layers"][LAYERS[0]]["localization"]
    assert loc["hit_rate"] is None and loc["reason"] == "no_visible_mask"
