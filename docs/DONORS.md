# Sampling reference images

Use the [CANDID-PTX cohort builder](CANDID_PTX.md) to create distinct development,
calibration, donor and test sets. Freeze its donor fingerprint and the sampling
settings before examining test results. Use opaque image keys independent of
diagnosis. Keep the private rows and pair manifest outside Git.

```python
from xraymind.cohorts import build_cohort
from xraymind.donors import retrospective, prospective, Observable

# rows contains normalized dictionaries as described in CANDID_PTX.md.
splits, audit = build_cohort(rows, dataset_version="local-v1", seed=42)
options = dict(seed=123, draws=4, donor_fingerprint=audit["partitions"]["donor"]["fingerprint"])

analysis = retrospective(splits, split="development", **options)
# Do not feed retrospective pairs or selection failures to a prospective scorer.
visible = dict(splits)
visible["test"] = [Observable.from_image(row) for row in splits["test"]]
scoring = prospective(visible, split="test", **options)
print(scoring.summary)
```

**Retrospective.** Within the same view and pneumothorax status, draw separately
from the same and opposite chest tube groups. Within each arm, sample distinct
patients uniformly without replacement and then one eligible image per patient.
A patient with eligible exams in both arms can contribute once to each arm.

**Prospective.** Match only on acquisition view. The image key seeds an
independent random stream per query. Identity and pixel digests support split
validation. Query labels never enter sampling or its fingerprint. The reference
pool remains the original donor split, including its frozen annotations.
Both protocols reject cross-partition patients, repeated images or pixel
digests, modified donor membership and donor-as-query requests.

Each match holds offsets into the query and donor lists independently sorted
by image_key. Rejoin only with the same frozen inputs. A tuple shorter than
draws has reason insufficient_patients or empty_stratum. No replacement,
view switching or borrowing from another partition occurs. Retain these
missingness counts in downstream reports. For repeated experiments provide a
prespecified series of seeds and record the Python version.

The summary groups counts by arm and reports distinct donor patients plus
effective diversity, defined as the squared total number of draws divided by
the sum of squared per-patient use counts (zero for no matches). It decreases
when a few patients dominate. Only share aggregate summaries after checking
small cell counts. Even row positions can be linked back to source records.

Run `python -m pytest -q tests/test_donors.py` from an installed checkout.
The nine synthetic cases cover label deletion and permutation, repeatability,
patient isolation, donor swaps, empty and scarce groups, and cohort integration.
No image files, model forwards or network calls are required.
