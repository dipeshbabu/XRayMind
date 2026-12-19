# Layerwise intervention study

Use this retrospective analysis on an isolated evaluation model. Run
`python -m pytest -q tests/test_tracing.py` from an installed checkout.
The CPU tests use a synthetic linear classifier with known weights and require
no downloads. Substituting zero for a channel with value 3 and weight 2 removes
6 logit units. Patching a channel with weight zero has no effect.

## Connect the study inputs

Use the frozen channel mapping from issue #6 and the retrospective pair
manifest from issue #5. These are data interfaces. The tracing module only
depends on the DenseNet adapter. For independent testing, supply a dictionary
such as `{"features.denseblock3": [0, 1]}` and aligned tensor batches.

```python
from xraymind.tracing import trace_layers

def run_study(adapter, channels, query_tensors, donor_tensors, groups, manifest):
    # Tensors and group labels must follow the manifest's image-key sort order.
    if manifest.mode != "retrospective":
        raise ValueError("Use matched retrospective pairs only")
    if any(m.reason for m in manifest.matches):
        raise ValueError("Report unmatched cases and form a complete subset first")
    by_pair = {(m.query, m.arm): m.donors for m in manifest.matches}

    def draws(arm):
        return [
            donor_tensors[[by_pair[i, arm][j] for i in range(len(query_tensors))]]
            for j in range(manifest.draws)
        ]

    return trace_layers(
        adapter, query_tensors, channels=channels,
        same=draws("same"), opposite=draws("opposite"), groups=groups,
        seeds=(0, 1, 2), pathology="Pneumothorax", atol=1e-6, rtol=1e-5,
    )
```

Pass `selected_channels(report)` from the probe implementation as `channels`.
Exclude the classifier head and ensure the checkpoint, layers and preprocessing
match the probe run. Use one short group label per query, for example
`ptx_1_tube_0`. Keep query records private and share only aggregate summaries
with adequate counts. The tracer cannot validate clinical labels or donor
alignment. Check those against the cohort and pair manifests first.
Never use ground-truth matching for prospective failure scoring.

## Read the output

* Each layer gets its own baseline. Effects are original minus edited target
  logits. A positive effect means the intervention lowered that logit.
* Arms are self, zero ablation, same tube status and opposite tube status.
  For each arm and draw, the selected set is compared with equally many
  channels drawn from its complement. A fixed seed reuses its set across
  donors. Reduce the selection if fewer than twice that many channels exist.
* Restoration replays the edited layer tensor, replacing the altered channels
  with their original values. A logit mismatch outside tolerance raises an
  assertion. Check evaluation mode and deterministic computation before
  interpreting failures.
* Each summary reports distinct query rows and total observations. Effects
  are averaged within query first. Selected minus random is the difference
  between the signed group means. Donor spread is the mean within-query,
  within-channel-set population standard deviation across draws. Seed spread
  holds the donor draw fixed and varies the random channel set. Missing
  replication yields null. Neither spread is a confidence interval.
* With D total same and opposite draws and S random seeds, the exact cost per
  layer per query is `1 + (1 + D) + 2 * (2 + D) * (1 + S)` forward passes,
  including baseline, donor/self capture, edits and restoration checks.
  Run in small batches. The output includes the measured total per example.

A zeroed or transplanted feature can create an off-distribution activation.
Use self checks, same-status controls and sensitivity to donor choice before
interpreting effects. DenseNet concatenates channels across layers, so the
first observed effect does not identify a feature's origin. The experiment
measures sensitivity to a model intervention and cannot establish clinical
causation.
