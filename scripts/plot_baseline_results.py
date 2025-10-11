"""Plot baseline classifier results.

Reads outputs from outputs/elastic_net and produces:
- Confusion matrix heatmap (PNG)
- One-vs-rest ROC curves (PNG)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/elastic_net", help="Directory with metrics and predictions")
    ap.add_argument("--out-dir", default="reports/figures", help="Where to save figures")
    return ap.parse_args()


def plot_confusion(in_dir: Path, out_dir: Path):
    cm_path = in_dir / "confusion_matrix.csv"
    cm = pd.read_csv(cm_path, index_col=0)
    labels = [c.replace("pred_", "") for c in cm.columns]
    # Convert index to true labels similarly
    true_labels = [i.replace("true_", "") for i in cm.index]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm.values, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=true_labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Test)")
    out = out_dir / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_roc(in_dir: Path, out_dir: Path):
    # Need probabilities and true labels
    probs_path = in_dir / "test_probabilities.csv"
    preds_path = in_dir / "test_predictions.csv"
    if not probs_path.exists() or not preds_path.exists():
        return
    proba = pd.read_csv(probs_path, index_col=0)
    preds = pd.read_csv(preds_path)
    y_true = preds["subtype_true"].values
    classes = [c.replace("proba_", "") for c in proba.columns]

    # Binarize labels per class
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls in classes:
        y_bin = (y_true == cls).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, proba[f"proba_{cls}"].values)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC (Test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_ovr.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion(in_dir, out_dir)
    plot_roc(in_dir, out_dir)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
