# Residual-preserving feature study

Run `python -m xraymind.sparse_demo --out study.json` from an installation
or use the Sparse feature study tab in Gradio. Use a fresh output path.
Run `python -m pytest -q tests/test_sparse_study.py` to check patient
separation, hidden-label invariance, null codes and restoration failures.

The fixture plants a tube-like shortcut at one spatial location in a
four-channel tensor. There are 64 development, 32 calibration and 40 test
examples. The frozen readout combines the means of the disease and shortcut
channels. Each split contains every binary disease and shortcut combination.
This tests the algorithm on a known signal. It provides no medical evidence.

## Protocol

For private studies, pass three [activation batches](SPARSE.md) in development,
calibration and test order to `xraymind.sparse_study.study`, followed by a
mapping from sample keys to `Labels(disease, tube, mask)` and a frozen callable
returning one raw target logit per example. Masks are optional binary tube
masks in original coordinates for center-cropped spatial exports. Keep
everything on CPU. Checkpoint and preprocessing must agree. Reserve the test
patients before choosing any features. The classifier cutoff is logit zero.

1. Fit a width-16 signed TopK dictionary with k=2 and rank-two PCA on
   development activations for each of seeds 7, 13 and 41. Use the same
   normalization for the raw channel comparison. A standardized linear
   logistic probe ranks spatially averaged coordinates by absolute tube
   coefficient. Break ties by index. Save the signed coefficient and a
   label-shuffle control. A tube candidate must exceed the largest absolute
   shuffled coefficient and have a mask hit in development. Other features
   remain ambiguous. These exploratory names do not establish specificity.
2. Zero one coordinate across every spatial position. Repeat with one
   disjoint random coordinate. Include reconstruction alone, then preserve
   the original minus reconstructed residual during each edit. Both the
   unchanged code and the restored edited code must recover the original
   logits to 1e-5 absolute tolerance. Report original minus changed logits.
   Zeroing a standardized channel replaces it with its development mean.
3. Fit the same regularized error ranker on disease probability and margin
   with and without the absolute edit effect. Fit the calibration sigmoid on
   calibration patients only. Both fitting splits need errors and successes.
   Use the [Phase 5 benchmark](RISK_BENCHMARK.md) on untouched patients with
   1,000 paired patient resamples and seed 42. The JSON includes curves,
   subgroup counts, uncertainty intervals and failure metrics. Localization
   is the fraction of eligible positive masks containing the signed peak.
   Flat, pooled and invisible regions have no eligible hit rate.

## Synthetic CPU results

Means across the three seeds. SD is population standard deviation across seeds.
Negative differences favor adding the intervention to the baseline at 32/40
retained. Each method uses one shared original call plus six downstream
readout calls per example per seed, including the two restoration checks.
The sparse code holds 16 coefficients per location, the channel probe four
and PCA two. Equal numbers of edits do not imply equal amounts of removed
signal or equal compute.

| Representation | Edit | Signed effect ± SD | Hit rate | Risk difference ± SD |
| --- | --- | ---: | ---: | ---: |
| Sparse | Selected | 0.355 ± 0.128 | 0.907 | −0.094 ± 0.026 |
| Sparse | Random | −0.004 ± 0.003 | 0.000 | −0.031 ± 0.000 |
| Channel probe | Selected | 0.021 ± 0.000 | 1.000 | 0.000 ± 0.000 |
| Channel probe | Random | 0.000 ± 0.000 | 0.150 | −0.031 ± 0.000 |
| PCA | Selected | 0.048 ± 0.000 | 1.000 | −0.031 ± 0.000 |
| PCA | Random | 0.009 ± 0.000 | 0.550 | 0.031 ± 0.000 |

The selected channel localized perfectly but gave no ranking gain. Some
random edits also improved ranking. PCA and channel selection are deterministic
on this fixture. Residual preservation controls reconstruction drift but
cannot ensure that edited activations occur naturally. Results can vary
with library versions, especially when directions tie.
