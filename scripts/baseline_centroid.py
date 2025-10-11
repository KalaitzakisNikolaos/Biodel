"""Nearest-centroid baseline for PAM50 classification.

Uses train+val to compute per-class centroids on z-scored features, then
classifies test samples by highest cosine similarity to centroids.
Saves metrics and predictions to outputs/centroid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with X.parquet|X.csv, y.csv, splits.csv")
    ap.add_argument("--out-dir", default="outputs/centroid", help="Where to save metrics and predictions")
    return ap.parse_args()


def load_X(in_dir: Path) -> pd.DataFrame:
    p_parquet = in_dir / "X.parquet"
    p_csv = in_dir / "X.csv"
    if p_parquet.exists():
        return pd.read_parquet(p_parquet)
    elif p_csv.exists():
        return pd.read_csv(p_csv, index_col=0)
    else:
        raise FileNotFoundError(f"Neither {p_parquet} nor {p_csv} found.")


def zscore_train_apply(X_train: pd.DataFrame, X_test: pd.DataFrame):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0, ddof=0)
    sigma = sigma.replace(0, 1.0)
    Xtr = (X_train - mu) / sigma
    Xte = (X_test - mu) / sigma
    return Xtr, Xte


def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # A: n x d, B: m x d  -> returns n x m
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_norm @ B_norm.T


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    # Train/val vs test ids
    ids_train = [i for i in splits[splits.isin(["train", "val"])].index if i in X.index and i in y.index]
    ids_test = [i for i in splits[splits == "test"].index if i in X.index and i in y.index]

    X_train = X.loc[ids_train]
    y_train = y.loc[ids_train]
    X_test = X.loc[ids_test]
    y_test = y.loc[ids_test]

    # Z-score
    Xtr, Xte = zscore_train_apply(X_train, X_test)

    # Build centroids per class
    classes = sorted(y_train.unique())
    centroids = []
    for c in classes:
        centroids.append(Xtr[y_train == c].mean(axis=0).values)
    C = np.vstack(centroids)  # k x d

    # Cosine similarity of test to centroids
    S = cosine_similarity_matrix(Xte.values, C)  # n_test x k
    probs = softmax(S, axis=1)
    pred_idx = np.argmax(S, axis=1)
    y_pred = [classes[i] for i in pred_idx]

    # Metrics
    metrics = {
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
    }
    try:
        # order columns as classes
        proba_df = pd.DataFrame(probs, index=X_test.index, columns=[f"proba_{c}" for c in classes])
        metrics["auroc_ovr"] = float(roc_auc_score(y_test, proba_df.values, multi_class="ovr"))
    except Exception:
        pass

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    # Save predictions and probabilities
    pd.DataFrame({
        "sample_id": X_test.index,
        "subtype_true": y_test.values,
        "subtype_pred": y_pred,
    }).to_csv(out_dir / "test_predictions.csv", index=False)
    if 'proba_df' in locals():
        proba_df.to_csv(out_dir / "test_probabilities.csv")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
