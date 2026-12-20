# External evaluation of two frozen checkpoints

Use `python -m pytest -q tests/test_external.py` to run a deterministic,
offline two-by-two study. The two tiny PyTorch classifiers have opposite
weights. The second cohort deliberately has no tube annotations. This is a
test of the evaluation code only.

## Prepare the protocol

1. Obtain each cohort through an authorized local source. Record its release,
   access terms and eligibility rules. For example, an authorized CANDID-PTX
   extract could serve as the original cohort and a separately licensed,
   independent pneumothorax dataset as the external cohort. No download or
   access agreement is performed by this module.
2. Verify the same target definition across sources. Map each raw label to
   1 (present), 0 (absent) or None (excluded). Unknown label codes fail.
   Only normalized AP and PA views are eligible. View exclusions are counted
   before uncertain labels. Missing tube status is None and remains in the
   overall denominator and an explicit unknown group.
3. Use stable opaque study and patient keys in a common linkage space. Check
   duplicate pixels separately. Reserve development, calibration, donor and
   future agreement-study patients. Pass their union as reserved_patients.
   If identifiers cannot be linked, do not claim patient independence.
4. For each dataset and checkpoint record pretraining overlap as known,
   excluded or unknown, based on training manifests. Omitted entries default
   to unknown. Document the evidence separately. Known or unverifiable
   overlap limits any interpretation as independent validation.

## Run

```python
import json
from pathlib import Path
from xraymind.external import Dataset, Pipeline, validate_external

# Each Exam supplies key, patient, view, local image, raw label and optional tube.
original = Dataset("original", release_a, access_a, "Pneumothorax",
                   {"yes": 1, "no": 0, "uncertain": None}, exams_a, overlap_a)
external = Dataset("external", release_b, access_b, "Pneumothorax",
                   {"positive": 1, "negative": 0}, exams_b, overlap_b)
pipelines = [
    Pipeline("first", scorer_a.eval(), "classifier", "crop224-v1", transform_a, cutoff_a),
    Pipeline("second", scorer_b.eval(), "classifier", "crop512-v2", transform_b, cutoff_b),
]
report = validate_external(pipelines, [original, external],
                           reserved_patients=reserved, seed=42, replicates=1000)
Path("external.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
```

Each transform is checkpoint-specific and returns an unbatched tensor.
Each scorer is an evaluation-mode nn.Module receiving the transformed batch
alone. It must expose target and preprocessing attributes matching the
pipeline, and return an N by 3 tensor of original disease probability,
baseline error probability and augmented error probability, in that order.
Use the same two frozen ranking models on both cohorts for each checkpoint.
The classifier path names the underlying checkpoint submodule used for
forward counting. See the executable Scorer fixture in tests/test_external.py.

Register all fitted parameters as weights or buffers. The runner checks
state digests before and after each cell and checks declared transform IDs.
It cannot verify arbitrary Python callbacks or detect incorrect label semantics.
Version transform implementations separately and never fit inside forward.
Any external recalibration requires a separate protocol, calibration patients
and output. The primary report explicitly disables it.

## Interpret the report

Each cell contains false positives, false negatives, high-confidence misses,
actual retained counts at the 80% target, full risk curves, subgroup results,
paired patient bootstrap intervals for risks and their difference. Contrasts
are descriptive risk changes (second minus first, external minus original).
They do not have cross-cell intervals. Positive risk changes indicate more
errors among retained exams. Report null and adverse changes too.

Timing covers transformation and inference, including device transfer.
Classifier forwards count module calls, not individual examples. Peak Python
allocation excludes native tensor storage. CUDA peak allocated bytes are
reported separately on GPU. Run in an isolated process without active
tracemalloc or concurrent profiling. Keep images, keys and detailed
predictions private. Review small cell counts before sharing aggregates.
