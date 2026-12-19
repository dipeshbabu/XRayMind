# Discover candidate channels

A probe measures whether a label is decodable. A high score alone cannot
establish that a classifier depends on the selected channels.

Start with a complete [activation export](ACTIVATIONS.md) containing only
development and test rows. Use the patient partitions from the cohort audit.
Join the private annotations to opaque activation keys using a local lookup.
Keep the same preprocessing and checkpoint for both splits. Exclude unknown
labels explicitly before export and report those exclusions separately.

```python
import json
from pathlib import Path
from xraymind.probes import Annotation, discover, selected_channels

# rows are private records in the project-specific data loader.
# Each mask is a binary array at source image resolution, or None.
annotations = {
    row.opaque_key: Annotation(row.patient_key, row.split, row.chest_tube, row.tube_mask)
    for row in rows
}
report = discover(manifest_path, annotations, target="chest_tube",
                  k=8, seeds=(11, 22, 33))
Path("tube-features.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
channels = selected_channels(report)
```

Repeat with pneumothorax labels and corresponding masks for a separate table.
Keep the target, layer set, channel budget and seeds fixed before evaluation.
For downstream tracing, use upstream layers only and select at most half of
each layer's channels to leave space for disjoint controls. Check the model
and preprocessing fingerprints before transferring a feature set.

## Reading the table

* The scaler sees only development rows. Each seed resamples whole development
  patients with replacement. Draws lacking a class are retried up to 100 times.
  Each layer uses absolute standardized logistic coefficients averaged across
  these fits, breaking ties by ascending channel index. The final signed
  coefficients come from refitting the selected subset on all development rows.
* Bootstrap standard deviations describe coefficient variation under a fixed
  scaler. They are not confidence intervals for held-out performance.
* Each seed supplies an equal-size uniform channel subset and a control
  reranked after shuffling development labels. Random subsets may overlap the
  selected set. All three probes use true test labels for scoring.
  Class counts are ordered negative then positive. AUPRC uses average precision.
  A single-class test split returns null for both metrics and includes a reason.
* Localization uses the pointing game on annotated test positives. The map
  sums signed standardized evidence over the chosen channels. The first
  row-major maximum must land inside the mask. Masks follow XRayCenterCrop
  and nearest cell-center sampling. Other transformations require matching
  mask preprocessing first. Report eligible, annotated and total positive
  counts because small regions can vanish at low resolution. Pooled layers
  have no spatial score.
* Only pooled features are retained across shards. Spatial localization
  rereads one shard at a time. Use trusted local tensor files with PyTorch
  supporting weights_only. No additional classifier forwards are required.

Run `python -m pytest -q tests/test_probes.py` for five offline checks,
including a synthetic mask and an intentionally leaked patient. Do not tune
the feature selection protocol against the test scores.
