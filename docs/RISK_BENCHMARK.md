# Evaluate frozen failure rankings at 80% coverage

Run a single evaluation on the held-out patients after model selection and
calibration. The benchmark accepts the score dictionary from issue #8. All
inputs must be in identical exam order. Use a private lookup to join scores
to evaluation labels. A patient may have multiple exams, each with a unique,
stable, opaque sample key assigned independently of outcome.

## Offline example

```python
from xraymind.risk_benchmark import benchmark, export_benchmark

predictions = {
    "probabilities": [0.05, 0.1, 0.7, 0.3, 0.8],
    "threshold": 0.5,
    "scores": {
        "baseline": [0.1, 0.2, 0.3, 0.4, 0.5],
        "augmented": [0.9, 0.2, 0.3, 0.4, 0.5],
    },
}
report = benchmark(
    predictions, truth=[1, 0, 1, 0, 1],
    patients=["A", "A", "B", "C", "D"], keys=list("abcde"),
    groups=["ptx_1_tube_1", "ptx_0_tube_0", "ptx_1_tube_0",
            "ptx_0_tube_0", "ptx_1_tube_0"],
    seed=42, replicates=1000,
)
print(report["primary"])
export_benchmark(report, "example-risk")
```

The only error in this synthetic example is the first exam. The baseline
keeps it, while the augmented ranking defers it. With four retained exams,
the primary difference is −0.25. These fixture values have no clinical meaning.

## Protocol

* Keep each disease prediction fixed at probability greater than or equal to
  the original threshold. Rank each method by increasing estimated failure
  probability. Break exact ties by ascending sample key. Keep the first
  ceil(4N/5) exams. The report includes achieved coverage. Evaluate groups
  within that same retained set, with no subgroup-specific reranking.
* The primary endpoint is augmented error rate minus baseline error rate.
  Negative values favor the augmented ranking. Zero or positive differences
  are valid results. Report them alongside intervals, subgroup counts and
  full curves. Do not retune on this cohort.
* Draw as many patients as observed with replacement from lexically sorted
  patient keys. Keep all exams for every draw, including multiplicities. Use
  the same draw for both methods, rerank, recompute the exam cutoff, and
  take the 2.5th and 97.5th percentiles of the paired risk differences.
  This interval conditions on the frozen models and can be degenerate for
  small samples or constant outcomes. Record seed and replicate count.
* AURC is the arithmetic mean of risk over every nonempty retained prefix.
  Error AUROC and average precision (AUPRC) treat classifier errors as positive
  and use full-cohort failure scores. Both are null with an explicit reason
  when all predictions have the same correctness. An empty group has null
  coverage. Groups with no retained exams have null risk.
* A high-confidence error has probability at least 0.90 assigned to the
  predicted class. High-confidence misses count false negatives within those
  errors. Report full counts and retained counts for each method.

The export requires a new directory and writes report.json with configuration,
cohort totals, primary endpoint and method results. The accompanying methods,
curves and subgroups CSVs contain aggregate values. Keep exports private until
reviewing small subgroup counts. Use nonidentifying method names. No per-exam
identifiers, scores or additional model forwards are required in the export.

Run `python -m pytest -q tests/test_risk_benchmark.py` to exercise the example,
cluster resampling, adverse findings, single-class outcomes and input guards.
