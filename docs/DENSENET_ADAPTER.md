# Inspect a TorchXRayVision DenseNet

Use a dedicated evaluation model in a single process. The factory bypasses the
inference model cache. Do not pass a shared API model to the constructor or
run concurrent forwards. Loading weights is opt-in and requires a trusted
TorchXRayVision checkpoint.

```python
from xraymind.densenet_adapter import DenseNetAdapter
from xraymind.preprocessing import prepare_xray_tensor

adapter = DenseNetAdapter.load()
x = prepare_xray_tensor("study.png")
donor = prepare_xray_tensor("reference.png")
inventory = adapter.inspect(x)
print(inventory.shapes, inventory.calls)
print(adapter.provenance())
result = adapter.patch(x, donor, pathology="Pneumothorax",
                       layer="features.denseblock3", channels=[0])
print(result.effect)
```

Inspection records each of four dense blocks, three transitions, final
normalization and linear classifier. It runs one forward and one extra head
call to check the full logit vector before sigmoid or operating point adjustment.
A paired patch uses three forwards. A positive effect means substitution
lowered the selected logit. Channel zero is illustrative and carries no
validated clinical interpretation.

Use a batch of paired single-channel tensors with matching shape, dtype and
device. The adapter rejects training mode, missing or repeated layer calls
during inspection, ambiguous labels and unknown patch targets. Run inspection
before interpreting a new checkpoint.

## Reproduce

From an installed checkout, run the CPU tests with
`python -m pytest -q tests/test_densenet_adapter.py tests/test_mechanistic.py`.
The real checkpoint test is skipped by default.

To opt in, set `XRAYMIND_REAL_CHECKPOINT=1` in the environment and run
`python -m pytest -q -s tests/test_densenet_adapter.py -k real_checkpoint`.
The test may download the weights. It uses a deterministic synthetic 224 by
224 grayscale ramp and its mirror, passes both through the same normalization,
and checks self patch, raw logits and post-patch prediction parity. It prints
the checkpoint SHA-256, package versions, preprocessing, layer shapes, call
counts and tolerances. This checks model wiring only. No radiographs are needed.
