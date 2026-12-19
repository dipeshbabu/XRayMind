# Patient-disjoint CANDID-PTX cohorts

The [dataset custodian's Figshare notice](https://figshare.com/articles/dataset/CANDID-PTX/14173982) says access is unavailable outside Health New Zealand. Check the current notice and applicable authorization before using a local copy. This module performs no downloads. Use synthetic fixtures for development. Keep images, source reports, patient mappings, per-image files and hashes in approved private storage. Review small cell disclosure risk before sharing even aggregate counts.

## Input contract

Prepare a UTF-8 CSV outside Git with one row per image and exactly these headers in any order.

| Field | Preparation |
| --- | --- |
| `patient_key` | Stable opaque patient key derived locally from the release patient index. Reuse across visits. |
| `image_key` | Unique opaque key for one image, independent of its filename or path. |
| `pixel_sha256` | SHA-256 hex digest of canonical decoded pixels, excluding DICOM metadata. Use the same shape, dtype and byte order convention throughout. |
| `view` | Normalize the acquisition view to AP or PA for frontal studies. Other or missing views are excluded. |
| `pneumothorax` | Map adjudicated pneumothorax presence or a verified nonempty annotation mask to 1. Use 0 only for confirmed absence. |
| `chest_tube` | Apply the same rule to visible chest tubes, independently of disease status. |

This is a normalized input contract. Raw release files require local preparation. Resolve multiple RLE segments for an image before exporting its row. A missing mask alone does not establish absence. Leave ambiguous or missing labels blank. Any value besides literal 0 or 1 excludes that image. Verify the pixel digest and patient mapping during preparation. The module compares supplied hashes and cannot detect near duplicates, remapped patients or falsified metadata.

Identical normalized rows collapse to one. Disagreements for the same image key or identical pixel digests under distinct image keys halt the run for review, including records later excluded by view or label. Missing keys and malformed digests also halt. Exclusion counts are mutually exclusive, with duplicate rows counted first, then unsupported views, then unknown labels.

## Build and inspect

From an installed checkout, supply the release identifier for your authorized local export and choose a new private output directory.

```bash
python -m xraymind.cohorts /private/annotations.csv /private/cohort-run-01 \
  --dataset-version "$RELEASE_ID" --seed 42 --checkpoint densenet121-res224-all
```

The CLI refuses ordinary Git working trees and existing output directories. Use access-controlled storage even outside Git. If a write fails, discard incomplete output and run again under a new name.

Patients are sorted by a hash of seed and opaque key. Largest remainders allocate 60% development, 10% calibration, 10% donor and 20% test. If a partition would be empty, a patient moves from the largest partition. Fewer than four eligible patients stops the run. All visits stay together. These are patient targets, with no guarantee of label balance. Changing cohort membership can change assignments. Freeze the manifest before selecting features.

- `development.jsonl`, `calibration.jsonl`, `donor.jsonl` and `test.jsonl` contain private per-image records. Do not expose test labels to prospective donor selection.
- `audit.json` contains eligibility, exclusion reasons, split fingerprints and all four disease-by-tube cells per partition, including zeros. A patient with different labels across visits may count in multiple cells. Do not sum patient cells to recover unique patients.
- Split fingerprints use SHA-256 of the sorted normalized per-partition records. Reordering the source CSV leaves fingerprints unchanged. Compare dataset version, seed and checkpoint separately.
- Training-source aliases follow the [TorchXRayVision model card](https://huggingface.co/torchxrayvision/densenet121-res224-all). Unknown checkpoint names yield null sources. Without linked training identities or image hashes, pretraining overlap is **unverifiable**, even when the listed datasets differ. The disjointness assertion covers the four local partitions only.

## Offline verification

```bash
python -m unittest discover -s tests -p test_cohorts.py -v
```

Six tests cover reordered rows, repeat visits, empty cells, invalid annotations, duplicate images, leakage, provenance and CLI output. The 20-patient fixture yields 12 development, 2 calibration, 2 donor and 4 test patients. No weights or real patient records are required.
