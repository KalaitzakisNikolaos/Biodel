"""Evaluate a saved classifier on a test (or validation) set.
"""
from __future__ import annotations
import argparse
import pathlib
import json
import joblib
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--features", required=True, help="Feature matrix (parquet) pathways/genes x samples")
    ap.add_argument("--labels", required=True, help="Labels CSV with 'label'")
    ap.add_argument("--out", default="metrics_eval.json")
    return ap.parse_args()


def main():
    args = parse_args()
    model_dir = pathlib.Path(args.model_dir)

    model = joblib.load(model_dir / "model.joblib")
    scaler = joblib.load(model_dir / "scaler.joblib")

    X = pd.read_parquet(args.features).T
    y = pd.read_csv(args.labels, index_col=0)["label"]

    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)
    metrics = {
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
    }
    # Try AUROC
    try:
        proba = model.predict_proba(X_scaled)
        metrics["auroc_ovr"] = roc_auc_score(y, proba, multi_class="ovr")
    except Exception:
        metrics["auroc_ovr"] = None

    pathlib.Path(args.out).write_text(json.dumps(metrics, indent=2))
    print("Evaluation metrics:", metrics)


if __name__ == "__main__":
    main()
