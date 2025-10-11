"""Stability selection for pathway-based logistic regression models.

For n_bootstrap resamples of the train+val set (stratified by class), fit a
LogisticRegression (Elastic Net by default) and record which pathways have non-zero
coefficients per class. Aggregate to per-class selection frequencies and save plots.

Inputs:
- --in-dir: feature directory with X.parquet/X.csv, y.csv, splits.csv
- --out-dir: directory to save stability outputs
- --model-dir: (optional) directory with a metrics.json or model.joblib to infer classes and defaults
- --n-bootstrap: number of bootstrap iterations (default 100)
- --C, --l1: LR hyperparameters (if not provided, attempt to read from model metrics; else fallback)
- --class_weight: none|balanced

Outputs:
- selection_frequencies_wide.csv: rows=classes, cols=pathways, values in [0,1]
- selection_frequencies_long.csv: long format (class,pathway,freq)
- top_stable_pathways.csv: top-K per class by frequency
- heatmap.png: heatmap of selection frequencies
- summary.json: parameters and seeds used
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Feature dir with X/y/splits")
    ap.add_argument("--out-dir", required=True, help="Directory to save outputs")
    ap.add_argument("--model-dir", default=None, help="Optional model dir to infer params/classes")
    ap.add_argument("--n-bootstrap", type=int, default=100)
    ap.add_argument("--C", type=float, default=None)
    ap.add_argument("--l1", type=float, default=None, help="l1_ratio for elastic net")
    ap.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--topk", type=int, default=10)
    return ap.parse_args()


def load_X(in_dir: pathlib.Path) -> pd.DataFrame:
    p_parquet = in_dir / "X.parquet"
    p_csv = in_dir / "X.csv"
    if p_parquet.exists():
        return pd.read_parquet(p_parquet)
    elif p_csv.exists():
        return pd.read_csv(p_csv, index_col=0)
    else:
        raise FileNotFoundError(f"Neither {p_parquet} nor {p_csv} found.")


def get_params_and_classes(model_dir: pathlib.Path | None, y: pd.Series):
    classes: List[str]
    params: Dict[str, float] = {}
    if model_dir is not None:
        metrics_path = model_dir / "metrics.json"
        if metrics_path.exists():
            try:
                m = json.loads(metrics_path.read_text())
                bp = m.get("best_params", {})
                if "C" in bp:
                    params["C"] = float(bp["C"])
                if "l1_ratio" in bp:
                    params["l1_ratio"] = float(bp["l1_ratio"])
            except Exception:
                pass
        # Load model to get classes if possible
        model_path = model_dir / "model.joblib"
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                final_est = getattr(model, "named_steps", {}).get("logisticregression", model)
                classes = list(getattr(final_est, "classes_", [])) or sorted(y.unique())
                return params, classes
            except Exception:
                pass
    classes = sorted(y.unique())
    return params, classes


def stratified_bootstrap_indices(y: pd.Series, rng: np.random.RandomState) -> List[str]:
    # y is indexed by sample IDs; return a list of sampled IDs with replacement, preserving class counts
    ids = []
    for cls, y_cls in y.groupby(y):
        cls_ids = list(y_cls.index)
        n = len(cls_ids)
        sampled = list(rng.choice(cls_ids, size=n, replace=True))
        ids.extend(sampled)
    rng.shuffle(ids)
    return ids


def main():
    args = parse_args()
    in_dir = pathlib.Path(args.in_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    # Train+val pool for bootstrap
    pool_ids = splits[splits.isin(["train", "val"])].index
    pool_ids = [i for i in pool_ids if i in X.index and i in y.index]
    X_pool = X.loc[pool_ids]
    y_pool = y.loc[pool_ids]

    # Params and classes
    params_hint, classes = get_params_and_classes(pathlib.Path(args.model_dir) if args.model_dir else None, y)
    C = args.C if args.C is not None else params_hint.get("C", 1.0)
    l1_ratio = args.l1 if args.l1 is not None else params_hint.get("l1_ratio", 0.3)
    cw = None if args.class_weight == "none" else "balanced"

    n_classes = len(classes)
    n_features = X_pool.shape[1]
    counts = np.zeros((n_classes, n_features), dtype=int)

    rng = np.random.RandomState(args.random_state)
    feature_names = list(X_pool.columns)
    class_to_index = {c: i for i, c in enumerate(classes)}

    for b in range(args.n_bootstrap):
        bs_ids = stratified_bootstrap_indices(y_pool, rng)
        X_bs = X_pool.loc[bs_ids]
        y_bs = y_pool.loc[bs_ids]

        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                multi_class="multinomial",
                l1_ratio=l1_ratio,
                C=C,
                max_iter=5000,
                n_jobs=1,
                random_state=rng.randint(0, 10_000_000),
                tol=1e-3,
                class_weight=cw,
            ),
        )
        try:
            model.fit(X_bs, y_bs)
            final_est = getattr(model, "named_steps", {}).get("logisticregression", model)
            coefs = getattr(final_est, "coef_", None)
            cls_lbls = list(getattr(final_est, "classes_", []))
            if coefs is None or len(cls_lbls) != n_classes:
                continue
            nz = (np.abs(coefs) > 0).astype(int)
            # Align class order
            for row, cls in enumerate(cls_lbls):
                r = class_to_index.get(cls, None)
                if r is None:
                    continue
                counts[r, :] += nz[row, :]
        except Exception:
            continue

    freq = counts.astype(float) / max(1, args.n_bootstrap)
    freq_df = pd.DataFrame(freq, index=classes, columns=feature_names)
    freq_df.to_csv(out_dir / "selection_frequencies_wide.csv")
    long_df = freq_df.reset_index().melt(id_vars="index", var_name="pathway", value_name="frequency").rename(columns={"index": "class"})
    long_df.to_csv(out_dir / "selection_frequencies_long.csv", index=False)

    # Top stable pathways per class
    records = []
    for i, cls in enumerate(classes):
        s = freq_df.iloc[i].sort_values(ascending=False).head(args.topk)
        for rank, (pw, val) in enumerate(s.items(), start=1):
            records.append({"class": cls, "pathway": pw, "frequency": float(val), "rank": rank})
    pd.DataFrame(records).to_csv(out_dir / "top_stable_pathways.csv", index=False)

    # Heatmap
    plt.figure(figsize=(max(10, n_features * 0.35), max(4, n_classes * 0.6)))
    sns.heatmap(freq_df, cmap="viridis", vmin=0.0, vmax=1.0, cbar_kws={"label": "Selection frequency"})
    plt.xlabel("Pathway")
    plt.ylabel("Class")
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap.png", dpi=200)
    plt.close()

    # Summary
    summary = {
        "n_bootstrap": args.n_bootstrap,
        "C": C,
        "l1_ratio": l1_ratio,
        "class_weight": (None if args.class_weight == "none" else args.class_weight),
        "n_classes": n_classes,
        "n_features": n_features,
        "random_state": args.random_state,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved stability selection outputs to {out_dir}")


if __name__ == "__main__":
    main()
