from __future__ import annotations
import argparse
import pathlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)


def load_embeddings(out_dir: pathlib.Path) -> pd.DataFrame | None:
    for name in ["embeddings.parquet", "embeddings.csv"]:
        p = out_dir / name
        if p.exists():
            if p.suffix == ".parquet":
                return pd.read_parquet(p)
            return pd.read_csv(p, index_col=0)
    return None


def load_probabilities(out_dir: pathlib.Path) -> pd.DataFrame:
    p = out_dir / "probabilities.csv"
    return pd.read_csv(p, index_col=0)


def load_predictions(out_dir: pathlib.Path) -> pd.DataFrame:
    p = out_dir / "predictions.csv"
    return pd.read_csv(p)


def plot_distribution_bar(counts: pd.Series, title: str, out_path: pathlib.Path):
    plt.figure(figsize=(6, 4))
    counts = counts.sort_values(ascending=False)
    ax = sns.barplot(x=counts.index, y=counts.values, palette="deep")
    ax.set_title(title)
    ax.set_ylabel("Samples")
    ax.set_xlabel("Subtype")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_umap(emb: pd.DataFrame, labels: pd.Series, title: str, out_path: pathlib.Path, seed: int = 42):
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2, random_state=seed)
        X2 = reducer.fit_transform(emb.values)
        df2 = pd.DataFrame({"x": X2[:, 0], "y": X2[:, 1], "label": labels.values}, index=emb.index)
        plt.figure(figsize=(6, 5))
        sns.scatterplot(data=df2, x="x", y="y", hue="label", s=8, linewidth=0, alpha=0.8)
        plt.title(title)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
    except Exception as e:
        print(f"[warn] UMAP plot skipped: {e}")


def plot_reliability_diagram(proba: pd.DataFrame, labels: pd.Series | None, classes: list[str], out_path: pathlib.Path, n_bins: int = 10):
    # Without ground-truth labels, we approximate with max-prob bins
    maxp = proba.max(axis=1).values
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(maxp, bins) - 1
    # Clamp indices to [0, n_bins-1] to avoid last-edge overflow when value==1.0
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    # If labels unavailable, just plot histogram of confidences
    plt.figure(figsize=(6, 4))
    counts = np.bincount(bin_ids, minlength=n_bins)
    plt.bar(bin_centers, counts / counts.sum(), width=1 / n_bins * 0.9)
    plt.xlabel("Predicted confidence (max softmax)")
    plt.ylabel("Fraction of samples")
    plt.title("Confidence histogram (proxy for calibration)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pred_confidence_violin(proba: pd.DataFrame, pred: pd.Series, out_path: pathlib.Path):
    # Confidence for the predicted class per sample
    classes = [c.replace("proba_", "") for c in proba.columns]
    proba_np = proba.values
    pred_idx = pred.map({c: i for i, c in enumerate(classes)}).values
    conf = proba_np[np.arange(len(proba_np)), pred_idx]
    df = pd.DataFrame({"pred_label": pred.values, "confidence": conf})
    plt.figure(figsize=(6, 4))
    ax = sns.violinplot(data=df, x="pred_label", y="confidence", cut=0, inner="box", scale="width")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Predicted class probability")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="Cohort name (e.g., METABRIC, GSE96058)")
    ap.add_argument("--outputs", nargs="+", required=True, help="One or more evaluator output dirs")
    ap.add_argument("--outdir", default="reports/figures", help="Where to save plots")
    args = ap.parse_args()

    out_root = pathlib.Path(args.outdir)
    ensure_dir(out_root)

    for out_dir in args.outputs:
        out_dir = pathlib.Path(out_dir)
        tag = f"{args.cohort}_{out_dir.name}"
        pred = load_predictions(out_dir)
        counts = pred["subtype_pred"].value_counts()
        plot_distribution_bar(counts, f"{args.cohort} {out_dir.name} subtype distribution", out_root / f"{tag}_dist.png")

        emb = load_embeddings(out_dir)
        if emb is not None:
            plot_umap(emb, pred["subtype_pred"], f"{args.cohort} {out_dir.name} UMAP (CVAE z)", out_root / f"{tag}_umap.png")

    # Confidence histogram
        proba = load_probabilities(out_dir)
        cls = [c.replace("proba_", "") for c in proba.columns]
        plot_reliability_diagram(proba, None, cls, out_root / f"{tag}_confidence.png")
    # Violin plot of predicted confidence
    plot_pred_confidence_violin(proba, pred["subtype_pred"], out_root / f"{tag}_confidence_violin.png")

    print(f"Saved plots to {out_root}")


if __name__ == "__main__":
    main()
