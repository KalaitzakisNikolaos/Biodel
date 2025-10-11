"""Sanity checks for data splits and baseline validity.

Checks:
- Split disjointness (no sample overlap)
- Class distribution across splits
- Exact-duplicate samples across splits (hash check)
- Quick permutation test (label shuffle) baseline

Outputs a JSON report to reports/sanity/sanity_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with X.parquet|X.csv, y.csv, splits.csv")
    ap.add_argument("--out-dir", default="reports/sanity", help="Where to write sanity report JSON")
    ap.add_argument("--perm-runs", type=int, default=3, help="Number of permutation runs for baseline")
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


def hash_vector(arr: np.ndarray) -> str:
    m = hashlib.md5()
    m.update(arr.tobytes())
    return m.hexdigest()


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    # Disjointness check
    ids_train = splits[splits.isin(["train", "val"])].index
    ids_test = splits[splits == "test"].index
    overlap = sorted(set(ids_train).intersection(set(ids_test)))

    # Class distribution
    def counts(idx):
        return y.loc[idx].value_counts().to_dict()
    class_dist = {
        "train_val": counts(ids_train),
        "test": counts(ids_test),
        "overall": y.value_counts().to_dict(),
    }

    # Exact duplicates across splits (hash-based)
    train_hash = {sid: hash_vector(X.loc[sid].values.astype(np.float32)) for sid in ids_train if sid in X.index}
    test_hash = {sid: hash_vector(X.loc[sid].values.astype(np.float32)) for sid in ids_test if sid in X.index}
    dup_pairs = []
    inv_train = {}
    for sid, h in train_hash.items():
        inv_train.setdefault(h, []).append(sid)
    for sid_t, h in test_hash.items():
        if h in inv_train:
            dup_pairs.append({"test_id": sid_t, "train_ids": inv_train[h]})

    # Permutation test (quick)
    # Subset to intersection
    train_ids = [i for i in ids_train if i in X.index and i in y.index]
    test_ids = [i for i in ids_test if i in X.index and i in y.index]
    X_train = X.loc[train_ids]
    y_train = y.loc[train_ids]
    X_test = X.loc[test_ids]
    y_test = y.loc[test_ids]

    rng = np.random.default_rng(42)
    perm_scores = []
    for r in range(args.perm_runs):
        y_perm = y_train.sample(frac=1.0, random_state=int(rng.integers(0, 1e9)), replace=False)
        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000, n_jobs=1, multi_class="multinomial"),
        )
        model.fit(X_train, y_perm)
        pred = model.predict(X_test)
        perm_scores.append(float(f1_score(y_test, pred, average="macro")))

    report = {
        "overlap_count": len(overlap),
        "overlap_ids": overlap[:10],
        "class_distribution": class_dist,
        "exact_duplicate_pairs": dup_pairs[:10],
        "perm_macro_f1_scores": perm_scores,
        "perm_macro_f1_mean": float(np.mean(perm_scores)) if perm_scores else None,
    }

    (out_dir / "sanity_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
