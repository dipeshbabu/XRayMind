import json
from dataclasses import replace

import pytest
import torch

from xraymind.sparse import (
    Batch,
    Config,
    Dictionary,
    benchmark,
    check_splits,
    evaluate,
    fit,
)


def batch(split, spatial=False):
    # Each observation contains exactly one signed planted direction.
    x = torch.cat([torch.eye(3), -torch.eye(3)]).repeat(4, 1)
    if spatial:
        x = x[:, :, None, None].expand(-1, -1, 2, 3)
    keys = tuple(f"{split}-{i}" for i in range(len(x)))
    return Batch(x, keys, keys, split, "block", "frozen", "crop")


def head(x):
    return x[:, 0].reshape(len(x), -1).mean(1)


@pytest.mark.parametrize("spatial", [False, True])
def test_sparse_recovery_and_reload(tmp_path, spatial):
    dev, test = batch("development", spatial), batch("test", spatial)
    configs = [Config("block", width=16, k=1, steps=100, seed=s) for s in (7, 13, 41)]
    results = benchmark(dev, test, head, configs)
    json.dumps(results, allow_nan=False)
    for row in results:
        assert row["sparse"]["mse"] < 0.01
        assert row["sparse"]["active_per_sample"] == 1
        assert row["sparse"]["explained_variance"] > 0.95
        assert row["sparse"]["logit_mae"] < 0.1
        assert row["pca"]["mse"] == pytest.approx(2 / 9)
    model = fit(dev, configs[0])
    file = tmp_path / "model.pt"
    model.save(file)
    restored = Dictionary.load(file, test)
    assert evaluate(restored, test, head) == {k: results[0][k] for k in ("sparse", "pca")}
    assert torch.equal(restored.encode(test.values), model.encode(test.values))
    for change in [{"layer": "wrong"}, {"checkpoint": "other"}, {"preprocessing": "new"}]:
        with pytest.raises(ValueError):
            Dictionary.load(file, replace(test, **change))


def test_constant_channels_and_null_variance():
    dev = batch("development")
    model = fit(replace(dev, values=torch.ones_like(dev.values)), Config("block", k=1, steps=2))
    test = replace(batch("test"), values=torch.ones_like(dev.values))
    metrics = evaluate(model, test, head)["sparse"]
    assert metrics["mse"] == 0 and metrics["dead_fraction"] == 1
    assert metrics["explained_variance"] is None


def test_training_and_evaluation_guards():
    dev, test = batch("development"), batch("test")
    with pytest.raises(ValueError, match="overlap"):
        check_splits(dev, replace(test, patients=dev.patients))
    with pytest.raises(ValueError, match="development"):
        fit(test, Config("block"))
    with pytest.raises(ValueError, match="PCA"):
        fit(dev, Config("block", k=4))
    with pytest.raises(ValueError, match="three"):
        benchmark(dev, test, head, [Config("block")] * 3)
    with pytest.raises(ValueError, match="finite"):
        replace(dev, values=dev.values * float("nan"))


@pytest.mark.parametrize(
    "options",
    [
        {"width": 0},
        {"k": 0},
        {"steps": -1},
        {"batch_size": True},
        {"seed": -1},
        {"width": 1, "k": 2},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        Config("block", **options)
