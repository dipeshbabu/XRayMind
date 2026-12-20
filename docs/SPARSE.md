# Sparse dictionaries on frozen activations

Run `python -m pytest -q tests/test_sparse.py` for the offline recovery study.
The planted fixture alternates signed unit vectors along three axes. Seeds 7,
13 and 41 each use 100 Adam steps and a 16-atom dictionary. With one active
coordinate, the expected reconstruction MSE is below 0.01 versus 2/9 for
rank-one PCA. These synthetic results only verify the implementation.

Use a complete [activation manifest](ACTIVATIONS.md) and a private lookup
mapping each opaque sample key to (patient key, split).

```python
from xraymind.sparse import Config, Dictionary, benchmark, fit, load_split

layer = "features.norm5"
dev = load_split(path, layer, "development", membership)
test = load_split(path, layer, "test", membership)
configs = [Config(layer, width=128, k=8, steps=500, seed=s) for s in (7, 13, 41)]
# head takes NC or NCHW and returns one frozen raw target logit per exam.
report = benchmark(dev, test, head, configs)
model = fit(dev, configs[0])
model.save("private-dictionary.pt")
reloaded = Dictionary.load("private-dictionary.pt", test)
```

Use an isolated CPU model in eval mode. Supply its actual downstream
computation, including any pooling and nonlinearities. A pooled export
cannot replay a head requiring spatial inputs. Checkpoint, preprocessing,
layer and sample shape must agree. Load trusted local dictionaries only.
Keep sample and patient keys private. Use check_splits before separate
fit/evaluate calls. The benchmark checks both identities automatically.

Each spatial location is a channel vector. Development means and population
standard deviations normalize each channel, with scale one on constants.
The encoder retains the k largest absolute coefficients with their signs.
Training minimizes normalized squared error on batches drawn with replacement
at learning rate 0.01. Decoder rows are normalized after each update.
PCA uses the same normalization and k components. Insufficient samples or
channels for that rank raise an error. The seed controls initialization and
batch draws. Exact ties can depend on PyTorch version.

Held-out MSE uses original units. Explained variance is one minus squared
error divided by variation around the held-out mean image, undefined on
constant data. Activity counts distinct features used anywhere per image.
Dead fraction counts features unused across the evaluation set. Signed drift
is reconstructed minus original logit. MAE reports absolute drift.

For N spatial vectors, C channels, width W and batch B, fitting materializes
the chosen split and uses roughly O(NC + CW + BW) floats plus SVD workspace.
Training costs O(steps × B × C × W) and thin PCA costs O(NC × min(N,C)).
Evaluation materializes the test codes. Each saved dictionary needs roughly
4 × C × (2W + k + 2) bytes plus serialization metadata. The CPU fixture
takes seconds and stores a few KiB. Start with small exports.
