"""Run the public NIH / Indiana pilot from local files. See docs/EXTERNAL_PILOT.md."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from xraymind.external import TARGET, Dataset, Exam, Pipeline, validate_external
from xraymind.failure import _train
from xraymind.preprocessing import prepare_xray_tensor

MODELS = ("densenet121-res224-all", "densenet121-res224-chex")
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_nih(root):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(root / "nih.parquet")
    ids = table.read(columns=["patient_id", "scan_id", "labels"]).to_pandas()
    ids["index"] = np.arange(len(ids))
    ids["Image Index"] = [f"{int(p):08}_{s:03}.png" for p, s in zip(ids.patient_id, ids.scan_id)]
    rows = ids.merge(
        pd.read_csv(ROOT / "data/NIH/Data_Entry_2017.csv"), on="Image Index", validate="one_to_one"
    )
    rows["positive"] = rows["Finding Labels"].str.contains("Pneumothorax")
    if len(rows) != len(ids) or not (rows.positive == rows.labels.map(lambda x: 8 in x)).all():
        raise ValueError("NIH annotation mismatch")
    rows["sort"] = rows["Image Index"].map(digest)
    eligible = rows[
        rows["View Position"].isin(["AP", "PA"])
        & (rows.positive | (rows["Finding Labels"] == "No Finding"))
    ]
    rows = eligible.sort_values("sort").drop_duplicates("patient_id")
    choices = rows.groupby("positive").head(128).copy()
    if len(choices) != 256:
        raise ValueError("Insufficient eligible NIH patients")
    choices["rank"] = choices.groupby("positive").cumcount()
    wanted = set(choices["index"])
    images = {}
    offset = 0
    for batch in table.iter_batches(128, columns=["image"]):
        for i in wanted.intersection(range(offset, offset + len(batch))):
            images[i] = batch.column(0)[i - offset].as_py()["bytes"]
        offset += len(batch)
    splits = [[], [], []]
    for row in choices.to_dict("records"):
        rank = row["rank"]
        splits[0 if rank < 64 else 1 if rank < 96 else 2].append(
            Exam(
                row["sort"],
                "nih-" + row["patient_id"],
                row["View Position"],
                images[row["index"]],
                str(int(row["positive"])),
            )
        )
    return splits


def read_indiana(root):
    import torchxrayvision as xrv

    meta = Path(xrv.__file__).parent / "data/nlmcxr_dicom_metadata.csv.gz"
    views = pd.read_csv(meta, low_memory=False)[["imageid", "View Position"]]
    p = pd.read_csv(root / "projections.csv")
    p["imageid"] = "CXR" + p.filename.str.replace(".dcm.png", "", regex=False)
    reports = pd.read_csv(root / "indiana_reports.csv", usecols=["uid", "MeSH"])
    p = p.merge(views, on="imageid").merge(reports, on="uid")
    p = p[(p.projection == "Frontal") & p["View Position"].isin(["AP", "PA"])]
    p = p.sort_values("filename").drop_duplicates("uid")
    p["positive"] = p.MeSH.str.contains("Pneumothorax", case=False, na=False)
    p = p[p.positive | (p.MeSH == "normal")].copy()
    p["sort"] = p.filename.map(digest)
    chosen = p.sort_values("sort").groupby("positive").head(24)
    return [
        Exam(
            r["sort"],
            f"iu-{r['uid']}",
            r["View Position"],
            (root / Path(r["filename"]).name).read_bytes(),
            str(int(r["positive"])),
        )
        for r in chosen.to_dict("records")
    ]


def transform(raw):
    with Image.open(io.BytesIO(raw)) as image:
        return prepare_xray_tensor(image)[0]


class Scorer(nn.Module):
    target = TARGET
    preprocessing = "xrv-center-224-uint8-v1"

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.index = model.pathologies.index(TARGET)
        weights = model.classifier.weight[self.index].detach()
        self.register_buffer("selected", weights.abs().topk(len(weights) // 8).indices)

    def features(self, x):
        captures = []

        def capture(_, inputs):
            captures.append(inputs[0].clone())

        with self.model.classifier.register_forward_pre_hook(capture):
            p = self.model(x)[:, self.index]
        w = self.model.classifier.weight[self.index, self.selected]
        effect = (captures[0][:, self.selected] * w).sum(1)
        return torch.stack([p, (p - 0.5).abs(), effect, effect.abs()], dim=1)

    @torch.no_grad()
    def calibrate(self, dev, cal):
        def design(rows):
            features = (
                torch.cat(
                    [
                        self.features(torch.stack([transform(e.image) for e in rows[i : i + 8]]))
                        for i in range(0, len(rows), 8)
                    ]
                )
                .double()
                .numpy()
            )
            errors = (features[:, 0] >= 0.5) != np.array([int(e.label) for e in rows])
            return features, errors.astype(int)

        x, y = design(dev)
        z, errors = design(cal)
        for width in (2, 4):
            fit = _train(x[:, :width], y, z[:, :width], errors, 42, 1.0)
            slope = fit["calibration"]["weights"][0]
            w = np.asarray(fit["linear"]["weights"]) / fit["scale"]
            bias = (
                slope * (fit["linear"]["intercept"] - w @ fit["mean"])
                + fit["calibration"]["intercept"]
            )
            self.register_buffer(
                f"rank{width}", torch.tensor([*list(w * slope), bias], dtype=torch.float64)
            )

    def forward(self, x):
        features = self.features(x).double()
        scores = [features[:, 0]]
        for weights in (self.rank2, self.rank4):
            scores.append((features[:, : len(weights) - 1] @ weights[:-1] + weights[-1]).sigmoid())
        return torch.stack(scores, dim=1)


def run(root):
    import torchxrayvision as xrv

    dev, cal, test = read_nih(root)
    external = read_indiana(root)
    rows = dev + cal + test + external
    if len({e.patient for e in rows}) != len(rows):
        raise ValueError("Repeated patient")
    fingerprints = {hashlib.sha256(transform(e.image).numpy().tobytes()).digest() for e in rows}
    if len(fingerprints) != len(rows):
        raise ValueError("Duplicate processed image")
    pipelines = []
    for name in MODELS:
        scorer = Scorer(xrv.models.get_model(name)).eval().requires_grad_(False)
        scorer.calibrate(dev, cal)
        pipelines.append(Pipeline(name, scorer, "model", scorer.preprocessing, transform, 0.5))
    datasets = [
        Dataset(
            name,
            version,
            access,
            TARGET,
            {"0": 0, "1": 1},
            exams,
            {MODELS[0]: "known", MODELS[1]: "unknown"},
        )
        for name, version, access, exams in (
            ("NIH", "ChestX-ray14 2017 shard 0/6", "chehablab/NIHChestXR", test),
            ("Indiana", "Open-i 2020 mirror", "raddar/chest-xrays-indiana-university", external),
        )
    ]
    report = validate_external(
        pipelines, datasets, reserved_patients=[e.patient for e in dev + cal]
    )
    report["config"].update(
        pilot_version=1,
        development=len(dev),
        calibration=len(cal),
        cross_source_patient_linkage="unavailable",
        duplicate_processed_images=0,
        torchxrayvision=xrv.__version__,
        cpu_threads=torch.get_num_threads(),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(args.root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
