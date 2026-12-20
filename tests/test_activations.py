import hashlib
import json
from collections import OrderedDict

import pytest
import torch
from torch import nn

from xraymind.activations import export_activations
from xraymind.densenet_adapter import DenseNetAdapter, LAYERS


class TinyNet(nn.Module):
    pathologies = ("target",)

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(OrderedDict(
            (name.split(".")[1], nn.Identity()) for name in LAYERS[:-1]
        ))
        self.classifier = nn.Linear(1, 1, bias=False)
        self.classifier.weight.data.fill_(2)
        self.batches = []

    def forward(self, x):
        self.batches.append(len(x))
        x = self.features(x)
        x.relu_()
        return self.classifier(x.mean((2, 3)))


LAYER = "features.norm5"


@pytest.fixture
def adapter():
    return DenseNetAdapter(TinyNet().eval())


def samples(n=7):
    for i in range(n):
        key = hashlib.sha256(str(i).encode()).hexdigest()
        yield key, torch.arange(4.).reshape(1, 2, 2) - i


def run(adapter, path, rows=None, **kwargs):
    options = dict(layers=[LAYER, "classifier"], shard_size=3, batch_size=2,
                   preprocessing="private/path:normalize-v1")
    options.update(kwargs)
    file = export_activations(adapter, samples() if rows is None else rows, path, **options)
    return json.loads(file.read_text())


def read(path, manifest, layer):
    return torch.cat([torch.load(path / shard["file"], weights_only=True)[layer]
                      for shard in manifest["shards"]])


@pytest.mark.parametrize("mode", ["pooled", "spatial"])
def test_order_schema_and_batch_independence(tmp_path, adapter, mode):
    p, q = tmp_path / "first", tmp_path / "second"
    a = run(adapter, p, mode=mode)
    assert adapter.model.batches == [2, 1, 2, 1, 1]
    b = run(adapter, q, batch_size=8, mode=mode)
    assert adapter.model.batches[-3:] == [3, 3, 1]
    assert a["complete"] and "private/path" not in json.dumps(a)
    assert [s["offset"] for s in a["shards"]] == [0, 3, 6]
    assert [k for s in a["shards"] for k in s["keys"]] == [k for k, _ in samples()]
    assert a["shards"][0]["tensors"]["classifier"] == {"shape": [3, 1], "dtype": "torch.float32"}
    for name in (LAYER, "classifier"):
        torch.testing.assert_close(read(p, a, name), read(q, b, name))
    raw = torch.stack([x for _, x in samples()])
    expected = raw if mode == "spatial" else raw.mean((2, 3))
    torch.testing.assert_close(read(p, a, LAYER), expected)
    torch.testing.assert_close(read(p, a, "classifier"), 2 * raw.relu().mean((2, 3)))
    assert all(not m._forward_hooks for m in adapter.model.modules())


def test_resume_after_input_interruption(tmp_path, adapter):
    def interrupted():
        yield from samples(4)
        raise RuntimeError("stop")

    p = tmp_path / "out"
    with pytest.raises(RuntimeError, match="stop"):
        run(adapter, p, interrupted())
    assert not json.loads((p / "manifest.json").read_text())["complete"]
    a = run(adapter, p, resume=True)
    assert adapter.model.batches == [2, 1, 2, 1, 1]
    assert run(adapter, p, resume=True) == a
    assert len(adapter.model.batches) == 5


def test_resume_rejects_changes(tmp_path, adapter):
    p = tmp_path / "out"
    run(adapter, p)
    changed = list(samples())
    changed[0][1].add_(1)
    for rows in [changed, reversed(list(samples())), samples(3), samples(8)]:
        with pytest.raises(ValueError):
            run(adapter, p, rows, resume=True)
    for opts in [dict(mode="spatial"), dict(preprocessing="new"), dict(layers=[LAYER])]:
        with pytest.raises(ValueError, match="Incompatible"):
            run(adapter, p, resume=True, **opts)
    adapter.model.classifier.weight.data.zero_()
    with pytest.raises(ValueError, match="Incompatible"):
        run(adapter, p, resume=True)


def test_invalid_keys_and_duplicate_across_shards(tmp_path, adapter):
    rows = list(samples())
    for i, extra in enumerate([rows[0], ("person.png", rows[0][1])]):
        with pytest.raises(ValueError, match="opaque"):
            run(adapter, tmp_path / str(i), rows + [extra])


def test_interrupted_write_and_corruption(tmp_path, adapter, monkeypatch):
    def fail(data, stream):
        stream.write(b"partial")
        raise OSError("interrupted")

    p = tmp_path / "incomplete"
    with monkeypatch.context() as local:
        local.setattr(torch, "save", fail)
        with pytest.raises(OSError):
            run(adapter, p)
    with pytest.raises(ValueError, match="Uncommitted"):
        run(adapter, p, resume=True)
    q = tmp_path / "corrupt"
    run(adapter, q)
    shard = q / "part-000000.pt"
    shard.write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        run(adapter, q, resume=True)
    shard.unlink()
    with pytest.raises(ValueError, match="Missing"):
        run(adapter, q, resume=True)


def test_resume_rejects_corrupt_schema_even_when_shard_bytes_match(tmp_path, adapter):
    root = tmp_path / "out"
    manifest = run(adapter, root)
    manifest["shards"][0]["tensors"][LAYER]["dtype"] = "torch.float64"
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        run(adapter, root, resume=True)


def test_forward_failure_cleanup(tmp_path, adapter, monkeypatch):
    def fail(x):
        raise RuntimeError("model failed")

    monkeypatch.setattr(adapter.model.classifier, "forward", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        run(adapter, tmp_path / "out")
    assert all(not module._forward_hooks for module in adapter.model.modules())
