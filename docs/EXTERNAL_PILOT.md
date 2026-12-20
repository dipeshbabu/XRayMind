# Two-checkpoint pneumothorax pilot

This small case-control study exercises the [external validation protocol](EXTERNAL_VALIDATION.md).
It compares two frozen TorchXRayVision DenseNets on NIH and Indiana University
radiographs. The endpoint is classification error among the first ceil(0.8 N)
studies retained by a failure ranker. It cannot establish clinical performance,
patient independence across sources or generalization beyond pretraining.

## Results

Risk is the percentage of retained exams with incorrect binary decisions.
Differences and paired 95% intervals are in percentage points.

| Cohort | Checkpoint | Retained | Baseline | Augmented | Difference [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| NIH | All | 52/64 | 30.8% | 32.7% | +1.9 [−7.7, +9.6] |
| NIH | CheXpert | 52/64 | 51.9% | 46.2% | −5.8 [−11.5, +7.7] |
| Indiana | All | 35/43 | 31.4% | 28.6% | −2.9 [−11.4, +5.7] |
| Indiana | CheXpert | 35/43 | 34.3% | 34.3% | 0.0 [−11.4, +11.4] |

Every interval includes zero. The added features showed no consistent
improvement. The CheXpert model missed 18 of the 19 Indiana positives
before selection. The case mix, source overlap and wide intervals limit
interpretation. This pilot does not validate a clinical decision rule.

## Sources and eligibility

* [NIH ChestX-ray14, Chehab Lab mirror](https://huggingface.co/datasets/chehablab/NIHChestXR/tree/adcb330b5861dc4b1de5697e49e45ebf45d7e28c/data).
  Credit Wang et al., CVPR 2017, and Chehab Lab. The mirror lists CC0.
  Use the first parquet shard and join all 18,687 images to the repository's
  NIH CSV by patient and scan number. Require agreement with the mirror's
  pneumothorax label. Include AP/PA positives and explicit No Finding controls.
  Sort by SHA-256 of filename, keep the first eligible study per patient,
  then take 64 development, 32 calibration and 32 test patients per class.
* [Indiana University Open-i, raddar mirror v2](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university).
  The mirror lists CC BY-NC-ND 4.0. Credit Demner-Fushman et al.,
  [Preparing a collection of radiology examinations for distribution and retrieval](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/).
  The source selected one study per patient. Use frontal projections with
  recorded AP or PA view from the TorchXRayVision DICOM metadata. Keep the
  lexically first eligible filename per UID. Include MeSH pneumothorax
  positives and explicit normal controls, up to 24 per class in SHA-256
  filename order. This yielded 19 positives and 24 controls.

All other labels and unverified views are excluded. All tube annotations
are unknown. The two sources use different annotation processes and image
resolutions. The enriched case mix excludes many challenging negatives.
Patient keys are disjoint within NIH. No duplicate transformed image was
found across the study. Identifiers cannot link individuals across sources.
The all-source checkpoint trained on both source collections, so overlap is
known at dataset level. Exact patient overlap is unknown for both checkpoints.
The second checkpoint was trained on CheXpert.

## Frozen scoring and reproduction

Both models use their 224-pixel XRV normalization and center crop, their own
named target index and their own operating-point normalization. A score of
0.5 is the fixed decision cutoff. Fit logistic error predictors on NIH using
probability and margin. Add the signed and absolute change in raw logit from
zeroing the top eighth of final channels by absolute target weight for the
augmented ranker. Compute that change exactly from the linear classifier
input and weights in the same forward. Calibrate both with separate NIH
patients, then freeze all fitted coefficients. No Indiana fitting or tuning
is performed. This ablation is distinct from the synthetic sparse study.

Install the package and pyarrow. Use TorchXRayVision 1.5.7. Keep images and
metadata outside Git. Put shard train-00000-of-00006.parquet in a private
directory as nih.parquet, along with indiana_reports.csv, indiana_projections.csv
renamed to projections.csv, and the selected normalized Indiana PNG files at
the directory root. The runner may download the two model checkpoints.

```bash
python -X utf8 scripts/external_pilot.py /private/data /private/report.json
python -m pytest -q tests/test_external.py tests/test_external_pilot.py
```

The [aggregate report](external_pilot.json) includes all four risk curves,
paired percentile intervals from 1,000 patient draws (seed 42), false positives,
false negatives, model fingerprints, forward counts and timings. Peak Python
allocation excludes native tensor storage. Timing includes preprocessing
and depends on hardware and system load. Checkpoint and cohort differences
are descriptive. There is no test-set recalibration.

Input SHA-256 digests in the order parquet, reports, projections

```text
e8654dabc0f7d209bab0c29ee749f65a5a182691aa1bd0b75aceff07287f9718
cd7257716f7be4aaf46e55a9ea266b69095372a2f23dc0e19e32a95b0f02e2e6
7af9c8a6b4f8ae695c654ecd4208edd193a37892a5607b7cb9e609dc997e6b7a
```
