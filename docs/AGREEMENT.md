# Cross-model agreement

Two checkpoints can produce equal scores because both respond to the same
shortcut, or because each uses a different feature. Compare signed interventions
in a shared concept space before asking whether those differences predict errors.

## Prepare the study

Reserve new evaluation patients **before** the experiments in #10. They must
also be absent from feature discovery, checkpoint selection, calibration,
donor pools and all previous evaluation. The API enforces development,
calibration and evaluation separation by patient and study key. Audit earlier
access separately because those records are outside this API.

For each cohort, join both checkpoints on the exact same opaque study keys.
Use #10's frozen pathology probabilities, harmonized target definition and
checkpoint-specific preprocessing. Validate concepts separately per checkpoint.
Use development-only concept selection and comparable effect definitions.
Channel positions never enter the agreement API.

For example, take the mean signed baseline-minus-intervened target logit
across a prespecified layer set and donor draws per concept. Standardize the
selection of layers, controls and channel budgets before inspecting evaluation.
Use #7's intervention methodology with prospective, label-blind donors for
predictive comparisons. The original retrospective matched arms use evaluated
labels and must stay out of this predictor. A fixed zero ablation per concept
is another label-blind option. Record the intervention protocol with the run.

```python
from xraymind.agreement import Model, Cohort, fit_agreement, evaluate_agreement

def prepare(split, patients, predictions_a, predictions_b, effects_a, effects_b):
    # patients maps opaque study key to opaque patient key.
    # predictions maps each study key to its probability.
    # effects maps each study key to {"air": effect, "tube": effect}.
    return Cohort(split, [
        Model("checkpoint_a", predictions_a, effects_a, {"air": 1, "tube": 1}),
        Model("checkpoint_b", predictions_b, effects_b, {"air": 1, "tube": 1}),
    ], patients)

# Construct dev, cal and reserved with split names "development",
# "calibration" and "evaluation". Each truth mapping holds binary labels.
frozen = fit_agreement(dev, cal, calibration_truth=cal_truth,
                       shortcuts=["tube"], threshold=0.5)
report = evaluate_agreement(frozen, reserved, truth=reserved_truth,
                            groups=reserved_groups, seed=42, replicates=1000)
print(report["primary"])
```

Directions encode the multiplier needed to orient effects consistently across
checkpoints. For intervention-minus-baseline use -1. Only include validated
named concepts. A concept absent from one model is listed as unsupported
and excluded globally. The comparison requires every requested shortcut
and at least one other shared concept. Missing values on any validated,
shared concept raise an error. Do not fill missing measurements with zeros.

## Quantities and conventions

Each checkpoint and concept gets a fixed scale equal to its development mean
absolute effect. A constant zero reference uses a unit divisor. Divide oriented
effects by these scales, then normalize each study's vector to unit L1 mass
per checkpoint. A zero vector remains zero.

* **Prediction disagreement** is the population standard deviation of the
  checkpoint probabilities for a study.
* **Concept disagreement** is the mean over checkpoint pairs of half the L1
  distance between normalized vectors. Identical vectors score zero and
  disjoint nonzero vectors score one. Zero against nonzero scores 0.5.
* **Shared shortcut reliance** sums the minimum common absolute mass over
  requested shortcuts, counting only effects of consistent sign across all
  checkpoints. Opposing effects or a zero vector suppress the common mass.
* **Zero vector fraction** distinguishes missing signal from ordinary agreement.

These quantities describe relative intervention effects. They cannot establish
that a feature is spurious or that the intervention was on distribution.

## Held-out comparison

Lock a single disease threshold. The fixed decision is based on the mean
checkpoint probability. Fit a regularized logistic error ranking on calibration
patients only, with the four quantities above and inverse penalty strength
one. Calibration needs correct decisions and errors. The ranking uses logits
without the constant intercept, which cannot affect order. The comparator
is raw probability disagreement. Neither method changes the disease decision.

Retain the lowest-risk ceil(0.8 times N) studies, breaking ties by ascending
study key. Estimate augmented minus baseline error rate with a paired 95%
percentile interval. Every draw resamples patients with replacement and brings
all their examinations into both methods. Recompute rankings and cutoffs per
draw. Negative differences favor augmentation. Intervals that include zero
are compatible with no improvement. Report observed subgroup counts at the
same global cutoff. Pass broad, nonidentifying group names, including an
explicit unknown category when annotations are unavailable.

Keep the in-memory fit, study diagnostics from agreement_features and all
input records private. Publish aggregate reports only after reviewing small
groups. The comparison itself uses no additional model forwards once effects
and predictions have been collected.

Run `python -m pytest -q tests/test_agreement.py` for offline synthetic tests.
They cover equal logits, channel reordering, reversed directions, zero effects,
mismatched support, patient separation and paired risk. No image data needed.
