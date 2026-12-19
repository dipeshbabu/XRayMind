# Mechanistic interpretability and reliability

XRayMind's research goal is to test whether internal model behavior helps identify errors that output confidence misses. The first experiment connects paired channel interventions to the existing selective prediction evaluator.

## Reproduce the offline check

From an installed checkout, run

```bash
python -m unittest discover -s tests -p test_mechanistic.py
python -m examples.mechanistic_demo
```

The example constructs six samples and a fixed linear model. Two errors come from a known shortcut. The donor sets that feature to zero. Both rankings evaluate the **original** predictions. One ranks by distance from the decision boundary and the other by 1 / (1 + absolute logit change). At four retained samples the margin ranking keeps both errors and the stability ranking keeps neither. At full coverage both retain the same two errors. This deliberately constructed example tests the plumbing. It supplies no evidence of medical performance.

## Using a frozen model

```python
from xraymind.mechanistic import patch_channels

# Use a dedicated model instance and preprocessed, row-aligned batches.
result = patch_channels(
    model.eval(), images, donors,
    layer="features.denseblock3",
    channels=[12, 28],
    head="classifier",
    target=model.pathologies.index("Pneumothorax"),
)
signed_logit_change = result.effect
```

Check names with `model.named_modules()` and verify the head emits raw logits for your checkpoint. The layer and channels above illustrate the API. They have no assigned clinical meaning. For DenseNet, a block output may contain channels carried forward from earlier layers. An effect there does not identify where a feature originated.

Each call runs three forwards. Selected NC or NCHW channels are replaced across all spatial positions. Positive effects mean the target logit fell after replacement. The output is sensitive to donor choice, correlated features and unrealistic activations. It measures an intervention on a model. A large effect alone cannot establish reliance on a specific clinical concept.

Do not run hooks on the shared cached API model. Use an isolated process without concurrent inference. Keep images, activations and identifiable records out of Git.

## Contributor roadmap

| Milestone | Deliverable | Completion check |
| --- | --- | --- |
| 1. Paired interventions | Logit capture, channel substitution, offline example | Self patch has zero effect, known signed effects match and hooks are removed on failure |
| 2. Model adapters | TorchXRayVision DenseNet integration and layer inventory | Check a real checkpoint against direct classifier output, verify prediction parity after patching and record checkpoint hash |
| 3. Reproducible cohorts | CANDID-PTX manifest and donor sampler | Report all four disease by tube groups, assert patient separation, record access terms and audit pretraining overlap |
| 4. Feature validation | Linear probes, matched donors, random controls and restoration | Select channels on development patients only, compare equal-size random sets and assess localization against annotations |
| 5. Failure detection | Compare confidence, tube presence, embeddings and intervention features | Freeze calibration and thresholds, report held-out risk at equal coverage, subgroup coverage and patient bootstrap intervals |
| 6. Generalization | Independent dataset and second checkpoint | Publish per-model results, failure cases, compute cost and reproducible configs |
| 7. Additional methods | Sparse autoencoders and cross-model concept agreement | Compare with simpler probes, quantify reconstruction effects and replicate across seeds |

## First study protocol

Start with pneumothorax and chest tube visibility. Split by patient before feature selection. Use a separate reference pool for donors. During mechanism analysis, match disease status and acquisition view while varying tube status. Include same-status donors, self patches and unrelated channels. Repeat across donors and report variation.

For prospective failure scoring, never use the evaluated patient's true disease label to choose donors. Fix the reference sampler on development data and use only information available at inference. Compare against a tube detector with the same input access. Keep an oracle using annotated tube status separate.

The primary comparison is the difference in error rate at 80% coverage between a calibrated baseline and the same baseline augmented with intervention features. Prespecify tie handling and resample patients jointly across methods. Also report full risk-coverage curves, retained counts per group and high-confidence errors. If added features provide no repeatable benefit, publish that result before expanding the method.

Contributions should include a deterministic CPU test, a documented failure mode and the additional forward-pass cost. Keep dataset downloads and GPU runs opt-in. Research use only.
