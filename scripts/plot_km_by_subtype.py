"""Plot Kaplan–Meier survival curves by subtype.

Reads clinical TSV with survival columns and a predictions CSV containing
sample_id, subtype_true, subtype_pred. Joins on a normalized TCGA sample ID
(e.g., TCGA-XX-XXXX-01) derived from predictions and from clinical sampleID.

Outputs KM plots grouped by predicted and true subtypes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--clinical",
        default="data/raw/clinical_tcga_brca.tsv",
        help="Clinical TSV with survival columns (OS_Time_nature2012, OS_event_nature2012)",
    )
    ap.add_argument(
        "--predictions",
        required=True,
        help="CSV with columns: sample_id, subtype_true, subtype_pred",
    )
    ap.add_argument(
        "--out-dir",
        default="reports/survival_km",
        help="Directory to write KM plots",
    )
    return ap.parse_args()


def normalize_tcga_sample_id(sample: str) -> str:
    """Map TCGA sample barcode variants to TCGA-XX-XXXX-YY format.

    - Predictions often look like TCGA-XX-XXXX-01A, clinical sampleID is TCGA-XX-XXXX-01
    - This function returns 'TCGA-XX-XXXX-YY' (first three hyphen parts + first two of the 4th)
    """
    if not isinstance(sample, str) or not sample.startswith("TCGA-"):
        return str(sample)
    parts = sample.split("-")
    if len(parts) < 4:
        return sample
    return "-".join(parts[:3] + [parts[3][:2]])


def load_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str)
    # Coerce survival fields
    for col in ["OS_Time_nature2012", "OS_event_nature2012"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Create normalized key from clinical 'sampleID'
    if "sampleID" in df.columns:
        df["sampleID_norm"] = df["sampleID"].astype(str).apply(normalize_tcga_sample_id)
    else:
        # Fallback: derive from bcr_sample_barcode or bcr_patient_barcode if present
        key = "bcr_sample_barcode" if "bcr_sample_barcode" in df.columns else "bcr_patient_barcode"
        if key in df.columns:
            df["sampleID_norm"] = df[key].astype(str).apply(normalize_tcga_sample_id)
        else:
            raise ValueError("Clinical file missing 'sampleID' and barcode fields")
    return df


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize predictions key
    if "sample_id" not in df.columns:
        raise ValueError("Predictions CSV must have 'sample_id' column")
    df["sampleID_norm"] = df["sample_id"].astype(str).apply(normalize_tcga_sample_id)
    return df


def km_plot(df: pd.DataFrame, group_col: str, out_path: Path, title: Optional[str] = None):
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import multivariate_logrank_test
    except Exception as e:
        raise RuntimeError(f"lifelines is required for KM plots: {e}")

    # Filter rows with survival info
    needed = ["OS_Time_nature2012", "OS_event_nature2012", group_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    dd = df.dropna(subset=["OS_Time_nature2012", "OS_event_nature2012", group_col]).copy()
    if dd.empty:
        raise ValueError("No rows with complete survival and grouping info")

    dd["time"] = dd["OS_Time_nature2012"].astype(float)
    dd["event"] = dd["OS_event_nature2012"].astype(int)

    kmf = KaplanMeierFitter()
    groups = sorted(dd[group_col].dropna().unique())

    plt.figure(figsize=(8, 6))
    for g in groups:
        mask = dd[group_col] == g
        if mask.sum() < 5:
            continue
        kmf.fit(dd.loc[mask, "time"], dd.loc[mask, "event"], label=f"{g} (n={int(mask.sum())})")
        kmf.plot(ci_show=False)

    # Global log-rank across groups
    try:
        lr = multivariate_logrank_test(dd["time"], dd[group_col], dd["event"])
        pval = lr.p_value
        subtitle = f"Log-rank p={pval:.2e}"
    except Exception:
        subtitle = None

    plt.xlabel("Days")
    plt.ylabel("Survival probability")
    if title:
        plt.title(title + (f"\n{subtitle}" if subtitle else ""))
    elif subtitle:
        plt.title(subtitle)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    clinical = load_clinical(Path(args.clinical))
    preds = load_predictions(Path(args.predictions))

    merged = preds.merge(
        clinical[["sampleID_norm", "OS_Time_nature2012", "OS_event_nature2012"]],
        on="sampleID_norm",
        how="inner",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # By predicted subtype
    km_plot(
        merged,
        group_col="subtype_pred",
        out_path=out_dir / "km_predicted_subtype.png",
        title="Overall survival by predicted PAM50 subtype",
    )

    # By true subtype (if present)
    if "subtype_true" in merged.columns:
        km_plot(
            merged,
            group_col="subtype_true",
            out_path=out_dir / "km_true_subtype.png",
            title="Overall survival by true PAM50 subtype",
        )

    print(f"Saved KM plots to {out_dir}")


if __name__ == "__main__":
    main()
