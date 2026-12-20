"""Synthetic cohort controls. No patient data, downloads or model weights."""

import csv
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from xraymind.cohorts import FIELDS, SPLITS, build_cohort, check_disjoint, main


def row(i, **changes):
    data = {
        "patient_key": f"synthetic-patient-{i}",
        "image_key": f"synthetic-image-{i}",
        "pixel_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
        "view": "AP" if i % 2 else "pa",
        "pneumothorax": str(i % 2),
        "chest_tube": str(i // 2 % 2),
    }
    return {**data, **changes}


def build(rows, **kwargs):
    return build_cohort(rows, dataset_version="synthetic-v1", **kwargs)


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i) for i in range(20)]

    def test_stable_reordering_and_seed(self):
        parts, audit = build(self.rows, seed=17)
        self.assertEqual((parts, audit), build(reversed(self.rows), seed=17))
        self.assertNotEqual(parts, build(self.rows, seed=18)[0])
        self.assertEqual([len(parts[s]) for s in SPLITS], [12, 2, 2, 4])
        for name, samples in parts.items():
            report = audit["partitions"][name]
            self.assertEqual(len(report["fingerprint"]), 64)
            self.assertEqual(len(report["groups"]), 4)
            for d in (0, 1):
                for t in (0, 1):
                    count = sum((x.pneumothorax, x.chest_tube) == (d, t) for x in samples)
                    self.assertEqual(report["groups"][f"ptx_{d}_tube_{t}"],
                                     {"patients": count, "images": count})

    def test_repeated_patient_and_empty_groups(self):
        rows = self.rows[:4] + [row(4, patient_key=self.rows[0]["patient_key"])]
        parts, audit = build(rows)
        self.assertEqual(audit["eligible"], {"patients": 4, "images": 5})
        self.assertEqual(sorted(map(len, parts.values())), [1, 1, 1, 2])
        split = next(name for name, images in parts.items() if len(images) == 2)
        groups = audit["partitions"][split]["groups"]
        self.assertEqual(groups["ptx_0_tube_0"], {"patients": 1, "images": 2})
        self.assertEqual(groups["ptx_1_tube_1"], {"patients": 0, "images": 0})

    def test_exclusions_and_provenance(self):
        rows = self.rows + [row(0), row(21, pneumothorax=""), row(22, chest_tube="-1"),
                            row(23, view="LAT"), row(24, chest_tube="uncertain")]
        _, audit = build(rows)
        self.assertEqual(audit["input_rows"], 25)
        self.assertEqual(audit["excluded_rows"],
                         {"duplicate_row": 1, "unknown_label": 3, "unsupported_view": 1})
        self.assertEqual(audit["dataset_version"], "synthetic-v1")
        self.assertIn("nih", audit["training_sources"])
        for checkpoint in (audit["checkpoint"], "unlisted"):
            report = build(rows, checkpoint=checkpoint)[1]
            self.assertEqual(report["pretraining_overlap"], "unverifiable")
            self.assertNotIn("synthetic-patient-", json.dumps(report))
        self.assertIsNone(build(rows, checkpoint="unlisted")[1]["training_sources"])

    def test_reject_conflicts_and_bad_keys(self):
        for bad in (row(0, pneumothorax="1"), row(0, image_key="other"),
                    row(21, patient_key=" "), row(21, pixel_sha256="invalid"),
                    row(21, image_key=""), row(21, extra="column")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build(self.rows + [bad])
        with self.assertRaisesRegex(ValueError, "four eligible"):
            build(self.rows[:3])

    def test_audit_detects_edited_partitions(self):
        for field in ("patient_key", "image_key", "pixel_sha256"):
            parts, _ = build(self.rows)
            source = parts["development"][0]
            parts["test"][0] = replace(parts["test"][0], **{field: getattr(source, field)})
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_disjoint(parts)

    def test_cli_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "fixture.csv", Path(tmp) / "private"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(self.rows)
            args = [str(path), str(out), "--dataset-version", "synthetic-v1"]
            main(args)
            self.assertEqual(json.loads((out / "audit.json").read_text()), build(self.rows)[1])
            for name in SPLITS:
                self.assertTrue((out / f"{name}.jsonl").read_text().strip())
            with self.assertRaises(FileExistsError):
                main(args)
