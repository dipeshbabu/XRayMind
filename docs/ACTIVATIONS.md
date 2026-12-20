# Stream DenseNet activations

Use a dedicated [DenseNet adapter](DENSENET_ADAPTER.md) with a single writer.
Install XRayMind, then run the following example with a new private directory
outside the repository. Loading the real model may download weights. No patient
images are needed for this example.

```python
from hashlib import sha256
from pathlib import Path
import numpy as np
from xraymind.activations import export_activations
from xraymind.densenet_adapter import DenseNetAdapter
from xraymind.preprocessing import prepare_xray_tensor

def examples():
    for i in range(7):
        # Synthetic keys only. For private data use stable, randomly assigned tokens.
        key = sha256(f"synthetic-{i}".encode()).hexdigest()
        ramp = np.arange(224 * 224, dtype=np.uint8).reshape(224, 224)
        yield key, prepare_xray_tensor(np.roll(ramp, i, axis=0))[0]

manifest = export_activations(
    DenseNetAdapter.load(), examples(), Path.home() / "private-xray-features",
    layers=["features.denseblock3", "features.norm5"],
    preprocessing="prepare_xray_tensor uint8 224 v1",
    mode="pooled", batch_size=2, shard_size=3,
)
print(manifest)
```

The example creates three tensor files containing 3, 3 and 1 rows. Each input
must be a preprocessed CHW tensor on the model device. Supply unique opaque
64-character lowercase hex tokens. Never use a patient identifier or a direct
hash of one. Store any mapping separately. The manifest omits input paths and
the preprocessing description. Treat all derived features and metadata as private.

## Read a shard

```python
import json
import torch

index = json.loads(manifest.read_text())
assert index["complete"]
first = index["shards"][0]
features = torch.load(manifest.parent / first["file"], map_location="cpu", weights_only=True)
for key, vector in zip(first["keys"], features["features.norm5"], strict=True):
    print(vector.shape)
```

Load trusted local files only. Use a PyTorch release supporting weights_only.
For each layer, pooled mode averages H and W. Spatial mode preserves NCHW.
NC outputs such as classifier logits remain NC. Hooks copy values before
downstream in-place operations. One forward runs per batch, restarting at
each shard boundary. The input buffer and output arrays each cover at most
one shard. Batch temporaries are bounded by the smaller of the two sizes.
Key checks and manifest metadata grow with the number of samples.

## Resume and integrity

Replay the full ordered input from the beginning with the same arguments and
`resume=True`. The exporter checks the model state fingerprint, preprocessing
fingerprint, layer order, mode, sizes, file hashes, input keys and input tensor
digests. Record transformations and their versions in the preprocessing string.
The checkpoint fingerprint covers loaded state tensors, not the serialized
checkpoint file. A completed run can be reverified but cannot be extended.

The manifest checksum detects accidental edits to row order and tensor metadata.
Exports made before this checksum was added must be regenerated.
Only clean committed prefixes can resume. Missing, corrupt or uncommitted files
require a fresh destination or restoration from a known good copy. Never use
a manifest marked incomplete as a finished cohort. Do not edit the manifest.

## Offline checks

Run `python -m pytest -q tests/test_activations.py` from a checkout. Eight
CPU tests exercise ordering, spatial and pooled outputs, input changes,
duplicate keys, interrupted writes, clean resume and exception cleanup.
