"""Plot pathway importances from a trained logistic regression model.

Inputs:
- --in-dir: directory containing model outputs (coefficients.csv, model.joblib optional)
- --out-dir: where to save plots (heatmap + per-class top-k barplots) and a CSV summary

The script infers class labels from model.joblib if available; otherwise uses the
row indices of coefficients.csv (e.g., class_0..class_4).
"""
from __future__ import annotations

import argparse
import pathlib
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Outputs dir with coefficients.csv (and model.joblib)")
    ap.add_argument("--out-dir", required=True, help="Directory to save plots")
    ap.add_argument("--topk", type=int, default=10, help="Top-K pathways per class by |weight|")
    return ap.parse_args()


def load_class_labels(in_dir: pathlib.Path, fallback_index: list[str]) -> list[str]:
    model_path = in_dir / "model.joblib"
    if model_path.exists():
        try:
            model = joblib.load(model_path)
            final_est = getattr(model, "named_steps", {}).get("logisticregression", model)
            classes = getattr(final_est, "classes_", None)
            if classes is not None and len(classes) == len(fallback_index):
                return [str(c) for c in classes]
        except Exception:
            pass
    # Fallback: attempt to map class_0.. to indices if present
    mapped = []
    for ridx in fallback_index:
        if isinstance(ridx, str) and ridx.startswith("class_"):
            try:
                mapped.append(int(ridx.split("_")[-1]))
                continue
            except Exception:
                pass
        mapped.append(ridx)
    return [str(m) for m in mapped]


def plot_heatmap(coef_df: pd.DataFrame, class_labels: list[str], out_path: pathlib.Path):
    plt.figure(figsize=(max(10, coef_df.shape[1] * 0.35), max(4, coef_df.shape[0] * 0.6)))
    sns.heatmap(
        coef_df,
        cmap="coolwarm",
        center=0.0,
        cbar_kws={"label": "Coefficient"},
        xticklabels=True,
        yticklabels=class_labels,
        square=False,
    )
    plt.ylabel("Class")
    plt.xlabel("Pathway")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_topk_per_class(coef_df: pd.DataFrame, class_labels: list[str], out_dir: pathlib.Path, topk: int) -> pd.DataFrame:
    records = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (row_idx, row) in enumerate(coef_df.iterrows()):
        label = class_labels[i] if i < len(class_labels) else str(row_idx)
        s_abs = row.abs().sort_values(ascending=False).head(topk)
        sub = row.loc[s_abs.index]
        # Collect for CSV summary
        for rank, (pathway, weight) in enumerate(sub.items(), start=1):
            records.append({
                "class": label,
                "pathway": pathway,
                "weight": float(weight),
                "abs_weight": float(abs(weight)),
                "rank": rank,
                "sign": "pos" if weight >= 0 else "neg",
            })

        # Bar plot with colors for sign
        colors = ["#3b82f6" if w >= 0 else "#ef4444" for w in sub.values]
        plt.figure(figsize=(max(6, topk * 0.7), 4.5))
        ax = sns.barplot(x=sub.values, y=sub.index, palette=colors, orient="h")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Top {topk} pathways • {label}")
        ax.set_xlabel("Coefficient")
        ax.set_ylabel("Pathway")
        plt.tight_layout()
        out_path = out_dir / f"importance_top{topk}_{label.replace('/', '_')}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
    return pd.DataFrame.from_records(records)


def main():
    args = parse_args()
    in_dir = pathlib.Path(args.in_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    coef_path = in_dir / "coefficients.csv"
    if not coef_path.exists():
        raise FileNotFoundError(f"coefficients.csv not found at {coef_path}")

    coef_df = pd.read_csv(coef_path, index_col=0)

    # Load class labels
    class_labels = load_class_labels(in_dir, list(coef_df.index))

    # Ensure ordering and types
    coef_df = coef_df.copy()
    coef_df.index = [str(i) for i in coef_df.index]

    # Heatmap for full coefficients
    heatmap_path = out_dir / "pathway_coefficients_heatmap.png"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plot_heatmap(coef_df, class_labels, heatmap_path)

    # Per-class top-k barplots
    topk_dir = out_dir / "per_class_topk"
    topk_df = plot_topk_per_class(coef_df, class_labels, topk_dir, args.topk)
    topk_df.to_csv(out_dir / f"pathway_importance_top{args.topk}.csv", index=False)

    print(f"Saved heatmap to {heatmap_path} and class barplots to {topk_dir}")


if __name__ == "__main__":
    main()
