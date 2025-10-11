"""Error analysis: per-class ROC, confusion heatmap, misclassification table, and KM by correctness.

Inputs:
- --in-dir: model output dir with test_predictions.csv and test_probabilities.csv
- --clinical: clinical TSV for KM (same as plot_km_by_subtype)
- --out-dir: where to save figures and tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix


def normalize_tcga_sample_id(sample: str) -> str:
    if not isinstance(sample, str) or not sample.startswith("TCGA-"):
        return str(sample)
    parts = sample.split("-")
    if len(parts) < 4:
        return sample
    return "-".join(parts[:3] + [parts[3][:2]])


def load_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str)
    for col in ["OS_Time_nature2012", "OS_event_nature2012"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    key = "sampleID" if "sampleID" in df.columns else ("bcr_sample_barcode" if "bcr_sample_barcode" in df.columns else "bcr_patient_barcode")
    if key not in df.columns:
        raise ValueError("Clinical file missing 'sampleID' and barcode fields")
    df["sampleID_norm"] = df[key].astype(str).apply(normalize_tcga_sample_id)
    return df


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--clinical", default="data/raw/clinical_tcga_brca.tsv")
    return ap.parse_args()


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(in_dir / "test_predictions.csv")
    probs = pd.read_csv(in_dir / "test_probabilities.csv", index_col=0)

    # sanity: align rows
    probs = probs.loc[preds["sample_id"].values]

    classes = [c.replace("proba_", "") for c in probs.columns]
    y_true = preds["subtype_true"].astype(str)
    y_pred = preds["subtype_pred"].astype(str)

    # Confusion heatmap
    labels = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_heatmap.png", dpi=200)
    plt.close()

    # Per-class ROC curves (one-vs-rest)
    y_onehot = pd.get_dummies(y_true, columns=classes)
    plt.figure(figsize=(7, 6))
    for c in classes:
        if c not in y_onehot.columns:
            continue
        fpr, tpr, _ = roc_curve(y_onehot[c].values, probs[f"proba_{c}"].values)
        try:
            auc = roc_auc_score(y_onehot[c].values, probs[f"proba_{c}"].values)
        except Exception:
            auc = np.nan
        plt.plot(fpr, tpr, label=f"{c} (AUROC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "roc_per_class.png", dpi=200)
    plt.close()

    # Misclassification table (highest confidence wrong predictions)
    preds["correct"] = (preds["subtype_true"] == preds["subtype_pred"]).astype(int)
    conf_scores = []
    for i, row in preds.iterrows():
        sid = row["sample_id"]
        pred_cls = row["subtype_pred"]
        conf = probs.loc[sid, f"proba_{pred_cls}"] if sid in probs.index and f"proba_{pred_cls}" in probs.columns else np.nan
        conf_scores.append(conf)
    preds["pred_confidence"] = conf_scores
    wrong = preds[preds["correct"] == 0].copy().sort_values(by="pred_confidence", ascending=False)
    wrong.head(50).to_csv(out_dir / "top_misclassifications.csv", index=False)

    # KM by correctness
    clinical = load_clinical(Path(args.clinical))
    preds["sampleID_norm"] = preds["sample_id"].astype(str).apply(normalize_tcga_sample_id)
    merged = preds.merge(
        clinical[["sampleID_norm", "OS_Time_nature2012", "OS_event_nature2012"]],
        on="sampleID_norm",
        how="inner",
    )

    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
        dd = merged.dropna(subset=["OS_Time_nature2012", "OS_event_nature2012"]).copy()
        dd["time"], dd["event"] = dd["OS_Time_nature2012"].astype(float), dd["OS_event_nature2012"].astype(int)
        kmf = KaplanMeierFitter()
        plt.figure(figsize=(7, 5))
        for corr in [1, 0]:
            mask = (dd["correct"] == corr)
            if mask.sum() < 5:
                continue
            label = "Correct" if corr == 1 else "Misclassified"
            kmf.fit(dd.loc[mask, "time"], dd.loc[mask, "event"], label=f"{label} (n={int(mask.sum())})")
            kmf.plot(ci_show=False)
        # log-rank between correct vs misclassified
        try:
            g1 = dd.loc[dd["correct"] == 1, "time"], dd.loc[dd["correct"] == 1, "event"]
            g0 = dd.loc[dd["correct"] == 0, "time"], dd.loc[dd["correct"] == 0, "event"]
            lr = logrank_test(g1[0], g0[0], event_observed_A=g1[1], event_observed_B=g0[1])
            subtitle = f"Log-rank p={lr.p_value:.2e}"
        except Exception:
            subtitle = None
        plt.xlabel("Days")
        plt.ylabel("Survival probability")
        plt.title("Overall survival: correct vs misclassified" + (f"\n{subtitle}" if subtitle else ""))
        plt.tight_layout()
        plt.savefig(out_dir / "km_correct_vs_misclassified.png", dpi=200)
        plt.close()
    except Exception:
        pass

    print(f"Saved error analysis to {out_dir}")


if __name__ == "__main__":
    main()
