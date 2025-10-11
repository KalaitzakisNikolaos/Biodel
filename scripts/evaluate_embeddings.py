"""Evaluate embeddings with a linear classifier.

Loads:
- embeddings (parquet, index = samples)
- labels CSV with a label column (default pam50_subtype)
- splits CSV with a split column (train/val/test)

Trains a multinomial logistic regression on train+val, evaluates on test,
and saves metrics and confusion matrix.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--label-col", default="pam50_subtype")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--outdir", required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    Z = pd.read_parquet(args.embeddings)  # samples x latent
    y = pd.read_csv(args.labels, index_col=0)[args.label_col].astype(str)
    splits = pd.read_csv(args.splits, index_col=0)["split"].astype(str)

    # Align
    common = Z.index.intersection(y.index).intersection(splits.index)
    Z = Z.loc[common]
    y = y.loc[common]
    splits = splits.loc[common]

    train_ids = splits.index[splits.isin(["train", "val"])].tolist()
    test_ids = splits.index[splits == "test"].tolist()

    Z_train = Z.loc[train_ids]
    y_train = y.loc[train_ids]
    Z_test = Z.loc[test_ids]
    y_test = y.loc[test_ids]

    cw = None if args.class_weight == "none" else "balanced"
    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(max_iter=2000, multi_class="multinomial", class_weight=cw)
    )
    clf.fit(Z_train, y_train)
    y_pred = clf.predict(Z_test)

    metrics = {
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "n_train": int(Z_train.shape[0]),
        "n_test": int(Z_test.shape[0]),
        "latent_dim": int(Z.shape[1]),
    }
    # AUROC OvR if proba available
    try:
        proba = clf.predict_proba(Z_test)
        metrics["auroc_ovr"] = float(roc_auc_score(y_test, proba, multi_class="ovr"))
    except Exception as e:
        metrics["auroc_ovr_error"] = f"{type(e).__name__}: {e}"

    # Save metrics
    (outdir / "embedding_eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Confusion matrix
    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels_sorted], columns=[f"pred_{l}" for l in labels_sorted])
    cm_df.to_csv(outdir / "embedding_eval_confusion_matrix.csv")

    print(f"Saved embedding eval metrics and confusion matrix to {outdir}")


if __name__ == "__main__":
    main()
