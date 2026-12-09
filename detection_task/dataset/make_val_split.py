#!/usr/bin/env python
"""Build the train/validation CSV used for training, so that checkpoints are no longer selected on the test set.

Every trainer (ours in detection_task/dinov2 and detection_task/dinov3, and Mammo-FM's src/codebase/train_detector.py)
hard-codes, for ViNDr:
    train = df[split == "training"],  validation (best-mAP checkpoint selection) = df[split == "test"]
and only reads df.head(2254). Before this script, that "validation" set was the real ViNDr test split on which
the final metrics are reported, which biases them upwards.

This script writes a CSV for training only, from the same first 2254 rows in the same order:
  - the real test rows are DROPPED (they can never influence training or checkpoint selection);
  - a held-out fraction of the training studies is relabelled split="test", so the unmodified trainers use it
    as their validation set; the column `split_role` says what each row really is ("training" / "validation").
The split is grouped by study_id (all boxes and views of a study stay on the same side) and stratified on the
rarest target finding of each study, so Mass / Suspicious Calcification / Focal Asymmetry are all present in
validation.

Evaluation keeps using the original CSV (vindr_detection_v1_folds.csv) and its real test split.

Usage:
    python make_val_split.py --data-dir /workspace/data/vindr_png
    # -> /workspace/data/vindr_png/vindr_detection_v1_trainval.csv
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 2254  # subset read by every trainer / evaluator (df.head(2254))
CONCEPTS = ["Mass", "Suspicious Calcification", "Focal Asymmetry"]


def parse_findings(value):
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return [str(v).strip() for v in parsed]
        except (ValueError, SyntaxError):
            pass
        return [v.strip().strip("'\"") for v in value.strip("[]").split(",") if v.strip()]
    return []


def count_annotations(df):
    findings = df["finding_categories"].map(parse_findings)
    return {c: int(findings.map(lambda f: c in f).sum()) for c in CONCEPTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="/workspace/data/vindr_png")
    parser.add_argument("--csv-file", default="vindr_detection_v1_folds.csv")
    parser.add_argument("--output-csv", default="vindr_detection_v1_trainval.csv")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = pd.read_csv(data_dir / args.csv_file, low_memory=False).head(N_ROWS)
    # vindr_detection_v1_folds.csv names ViNDr's study_id "patient_id" (same values as finding_annotations.csv).
    sid = "study_id" if "study_id" in df.columns else "patient_id"
    for col in (sid, "split", "finding_categories"):
        if col not in df.columns:
            raise KeyError(f"Column {col!r} missing from {data_dir / args.csv_file}")

    train = df[df["split"] == "training"].copy()
    n_test = int((df["split"] == "test").sum())
    if len(train) + n_test != len(df):
        raise ValueError(f"Unexpected split values: {sorted(df['split'].unique())}")

    # Stratum of a study = its rarest target finding (rarity measured on the training rows), "none" otherwise.
    train_counts = count_annotations(train)
    rarity = sorted(CONCEPTS, key=lambda c: train_counts[c])
    study_findings = train.groupby(sid)["finding_categories"].apply(
        lambda s: set().union(*map(set, s.map(parse_findings))))
    strata = study_findings.map(lambda f: next((c for c in rarity if c in f), "none"))

    rng = np.random.default_rng(args.seed)
    val_studies = set()
    for stratum, studies in strata.groupby(strata):
        ids = np.array(sorted(studies.index))
        rng.shuffle(ids)
        n_val = max(1, int(round(args.val_frac * len(ids))))
        val_studies.update(ids[:n_val].tolist())

    out = train.copy()
    is_val = out[sid].isin(val_studies)
    out["split_role"] = np.where(is_val, "validation", "training")
    out["split"] = np.where(is_val, "test", "training")  # trainers read split == "test" as their validation set

    # Sanity checks: no study on both sides, no real test row left.
    assert not set(out.loc[is_val, sid]) & set(out.loc[~is_val, sid])
    assert set(out[sid]).isdisjoint(set(df.loc[df["split"] == "test", sid]))

    out_path = data_dir / args.output_csv
    out.to_csv(out_path, index=False)

    print(f"Read {len(df)} rows ({len(train)} training, {n_test} test) from {data_dir / args.csv_file}")
    print(f"Wrote {len(out)} rows to {out_path} (real test rows dropped)")
    print(f"{'':<12}{'studies':>9}{'rows':>7}" + "".join(f"{c:>27}" for c in CONCEPTS))
    for role, part in [("training", out[~is_val]), ("validation", out[is_val]),
                       ("test (eval)", df[df["split"] == "test"])]:
        counts = count_annotations(part)
        print(f"{role:<12}{part[sid].nunique():>9}{len(part):>7}" + "".join(f"{counts[c]:>27}" for c in CONCEPTS))


if __name__ == "__main__":
    main()
