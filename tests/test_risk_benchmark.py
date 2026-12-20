import csv
import json

import numpy as np
import pytest

from xraymind.risk_benchmark import GROUPS, benchmark, export_benchmark


def evaluate(*, order=(0, 1, 2, 3, 4), truth=(1, 0, 1, 0, 1),
             p=(0.05, 0.1, 0.7, 0.3, 0.8), baseline=(0, 0, 0, 0, 0),
             augmented=(1, 0, 0, 0, 0), patients=("A", "A", "B", "C", "D"),
             keys=("a", "b", "c", "d", "e"), threshold=0.5):
    def rows(values):
        return [values[i] for i in order]

    groups = [f"ptx_{y}_tube_{int(i == 0)}" for i, y in enumerate(truth)]
    predictions = dict(probabilities=rows(p), threshold=threshold,
                       scores=dict(baseline=rows(baseline), augmented=rows(augmented)))
    return benchmark(predictions, truth=rows(truth), patients=rows(patients),
                     groups=rows(groups), keys=rows(keys), seed=11, replicates=50)


def test_ranking_ties_subgroups_and_curves():
    result = evaluate()
    assert result == evaluate(order=(3, 4, 2, 1, 0))
    primary = result["primary"]
    assert primary["risk_difference"] == -0.25 and primary["retained"] == 4
    assert primary["coverage"] == 0.8
    assert result["cohort"]["high_confidence_misses"] == 1
    b, a = (result["methods"][key] for key in ("baseline", "augmented"))
    assert b["aurc"] == pytest.approx((1 + 1/2 + 1/3 + 1/4 + 1/5) / 5)
    assert a["aurc"] == pytest.approx(0.04)
    assert a["error_auroc"] == a["error_auprc"] == 1.0
    assert a["high_confidence_misses_retained"] == 0
    assert set(a["subgroups"]) == set(GROUPS)
    assert a["subgroups"]["ptx_1_tube_1"]["coverage"] == 0
    assert a["subgroups"]["ptx_1_tube_1"]["risk"] is None
    assert a["subgroups"]["ptx_0_tube_1"]["coverage"] is None
    assert sum(s["retained"] for s in a["subgroups"].values()) == 4
    assert a["curve"][-1] == b["curve"][-1] == dict(coverage=1, risk=0.2, retained=5)


def test_bootstrap_keeps_exams_together_and_recomputes_cutoff():
    # A contributes two exams. In each replicate, only the first A exam is
    # erroneous. The baseline keeps these first, the augmented method last.
    rng = np.random.default_rng(11)
    expected = []
    for _ in range(50):
        copies = int((rng.integers(4, size=4) == 0).sum())
        n = 4 + copies
        k = int(np.ceil(0.8 * n))
        expected.append((max(0, k - 4) - copies) / k)
    result = evaluate()
    assert result["config"]["replicates"] == 50
    assert result["primary"]["ci95"] == pytest.approx(np.percentile(expected, [2.5, 97.5]))


@pytest.mark.parametrize("p, risk", [(0.1, 0.0), (0.9, 1.0)])
def test_single_disease_and_error_class(p, risk):
    result = evaluate(truth=[0] * 5, p=[p] * 5)
    assert result["primary"]["ci95"] == [0., 0.]
    for row in result["methods"].values():
        assert row["error_auroc"] is None and row["error_auprc"] is None
        assert row["undefined_reason"] == "single_error_class"
        assert row["risk"] == risk


def test_rounding_and_adverse_result():
    short = evaluate(order=(0, 1, 2, 3))
    assert short["primary"]["coverage"] == 1.0
    adverse = evaluate(baseline=[1, 0, 0, 0, 0], augmented=[0] * 5)
    assert adverse["primary"]["risk_difference"] == 0.25
    assert evaluate(threshold=0.8)["cohort"]["errors"] == 2


def test_aggregate_output(tmp_path):
    report = evaluate(patients=["private-name"] * 5, keys=[f"secret-{i}" for i in range(5)])
    root = export_benchmark(report, tmp_path / "export")
    assert json.loads((root / "report.json").read_text()) == report
    for section, count in [("curves", 10), ("subgroups", 8), ("methods", 2)]:
        with (root / f"{section}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    for file in root.iterdir():
        assert "private-name" not in file.read_text() and "secret-" not in file.read_text()
    with pytest.raises(FileExistsError):
        export_benchmark(report, root)


@pytest.mark.parametrize("args", [
    dict(keys=["same"] * 5), dict(augmented=[np.nan] * 5), dict(p=[1.1] * 5),
    dict(truth=[-1] * 5), dict(patients=[""] * 5), dict(order=[]),
    dict(patients=["A", "A ", "B", "C", "D"]), dict(keys=["a", "a ", "b", "c", "d"]),
])
def test_reject_invalid_input(args):
    with pytest.raises(ValueError):
        evaluate(**args)
