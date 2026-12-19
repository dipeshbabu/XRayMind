# Predicting errors on a frozen classifier

The target is one when the classifier decision (pathology probability at least
the fixed threshold) differs from the binary reference label. Higher output
scores mean higher estimated error risk. This is an offline research workflow.

## Prepare each split

Use patient-disjoint development, calibration, donor and test partitions.
The fitter checks development against calibration. Verify the full cohort
with check_disjoint before scoring because the scorer receives no identities.
Freeze the classifier, preprocessing, concept selections, donor pool, seed and
sampling rule. Use out-of-fold predictions for any auxiliary model trained on
the same development patients. Do not select channels or tune on test results.

The bridge below consumes the prospective manifest from #5 and the isolated
adapter from #2. Both channel maps come from selected_channels in #6. Use
the same upstream layer names and equal channel budgets. The retrospective
same/opposite arms from #7 use evaluated labels and are rejected here.

```python
from xraymind.failure import Inputs, prospective_effects

def prepare(manifest, images, donors, probabilities, embeddings, adapter,
            tube_channels, disease_channels, predicted_tube=None, ensemble=None):
    effects = prospective_effects(
        adapter, manifest, images, donors,
        tube_channels=tube_channels, pathology_channels=disease_channels,
    )
    return Inputs(probabilities, embeddings, effects, predicted_tube, ensemble)
```

Query and reference tensors must follow their respective image-key sort
orders from the pair manifest. Verify alignment before calling. Each donor
and layer takes six model forwards, three for each channel set. For existing
measurements supply Effects directly. Each row maps each layer name to ordered
pairs of signed logit changes [tube, pathology], one pair per available donor.
Missing matches use empty lists. Preserve the same protocol dictionary across
splits, including the donor fingerprint, ordered channel sets, draws and seed.

## Fit, freeze and score

```python
import json
from pathlib import Path
from xraymind.failure import fit_failure_models, predict_failures

artifact = fit_failure_models(
    development, calibration, development_truth=y_dev, calibration_truth=y_cal,
    development_patients=dev_patients, calibration_patients=cal_patients,
    threshold=0.5, seed=42, strength=1.0,
)
path = Path("failure-models.json")
path.write_text(json.dumps(artifact, allow_nan=False), encoding="utf-8")
frozen = json.loads(path.read_text(encoding="utf-8"))
predictions = predict_failures(frozen, test_inputs)
```

Pass predictions directly to the benchmark in #9. Keep predictions private.
The fitted artifact includes feature widths, block order, normalization,
coefficients, intercepts, calibration, disease threshold and protocol.
The baseline uses original probability, absolute distance from the decision
threshold, binary entropy in nats and embedding coordinates. Predicted tube
probability and ensemble standard deviation are optional and must be present
consistently. Each block except raw probability also has a standalone probe.

The augmented model adds these blocks in order.

1. Donor sensitivity includes the fraction of requested donors available, a
   missing flag and the two population standard deviations across donors
   averaged over layers.
2. Layerwise effects are signed means across donors in alphabetical layer
   order, tube then pathology.
3. Relative reliance is mean absolute tube effect divided by the sum of both
   mean absolute effects. Zero totals return zero and set a separate flag.

Missing effects use zeros plus the availability indicators. Shared channels
can move both effects. The ratio alone cannot establish causal specificity.
Three ablations each omit one block. All predictors use the same fixed
inverse L2 regularization strength, development-only scaling and logistic
regression. A second logistic fit on calibration logits uses C=1. Both splits
must contain errors and correct decisions. No test-time fitting occurs.

For a retrospective oracle only, provide oracle_tubes=(dev_tube, cal_tube)
and call score_oracle(artifact, test_tube) separately. Never pass annotations
as predicted tube probabilities.

Run `python -m pytest -q tests/test_failure.py` for seven synthetic CPU checks.
These include a planted signal, serialization, calibration separation,
protocol mismatch, hidden labels, missing donors and zero denominators.
