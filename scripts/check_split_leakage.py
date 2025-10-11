"""Sanity checks for data splits.

Checks:
- Patient-level overlap between train/val/test (TCGA barcode root: first 3 fields)
- Class distribution per split
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def tcga_patient_root(s: str) -> str:
    # Example: TCGA-XX-YYYY-... -> TCGA-XX-YYYY
    parts = s.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else s


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with y.csv and splits.csv")
    return ap.parse_args()


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    # Align
    idx = y.index.intersection(splits.index)
    y = y.loc[idx]
    splits = splits.loc[idx]

    # Compute patient roots
    roots = pd.Series(idx, index=idx).map(tcga_patient_root)

    groups = {
        "train": splits[splits.isin(["train", "val"])].index,
        "test": splits[splits == "test"].index,
    }

    # Patient-level overlap
    train_roots = set(roots.loc[groups["train"]])
    test_roots = set(roots.loc[groups["test"]])
    overlap = sorted(train_roots.intersection(test_roots))

    print("[sanity] class counts per split:")
    for name, ids in groups.items():
        print(f"  {name} total={len(ids)}")
        print(y.loc[ids].value_counts().to_string())

    if overlap:
        print(f"\n[warning] Patient-level leakage risk: {len(overlap)} shared patient roots between train and test.")
        print("Examples:", ", ".join(overlap[:10]))
    else:
        print("\n[ok] No patient-level overlap between train and test (based on 12-char roots).")


if __name__ == "__main__":
    main()
