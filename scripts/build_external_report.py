from __future__ import annotations
import argparse
import pathlib
import math
import json
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)


def load_predictions(out_dir: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(out_dir / "predictions.csv")


def load_probabilities(out_dir: pathlib.Path) -> pd.DataFrame | None:
    p = out_dir / "probabilities.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0)
    return None


def load_embeddings(out_dir: pathlib.Path) -> pd.DataFrame | None:
    for name in ["embeddings.parquet", "embeddings.csv"]:
        p = out_dir / name
        if p.exists():
            if p.suffix == ".parquet":
                return pd.read_parquet(p)
            else:
                return pd.read_csv(p, index_col=0)
    return None


def plot_distribution(ax, pred_df: pd.DataFrame, title: str):
    counts = pred_df["subtype_pred"].value_counts().sort_values(ascending=False)
    sns.barplot(ax=ax, x=counts.index, y=counts.values, palette="deep")
    ax.set_title(title)
    ax.set_ylabel("Samples")
    ax.set_xlabel("")
    ax.tick_params(axis='x', rotation=30)


def plot_kde_confidence(ax, proba: pd.DataFrame, pred_df: pd.DataFrame, title: str):
    classes = [c.replace("proba_", "") for c in proba.columns]
    proba_np = proba.values
    pred_idx = pred_df["subtype_pred"].map({c: i for i, c in enumerate(classes)}).values
    conf = proba_np[np.arange(len(proba_np)), pred_idx]
    try:
        sns.kdeplot(ax=ax, x=conf, fill=True, common_norm=False)
    except Exception:
        ax.hist(conf, bins=30, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Predicted class probability")
    ax.set_ylabel("Density")


def softmax_entropy(proba: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(proba, eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def plot_umap_entropy(out_dir: pathlib.Path, proba: pd.DataFrame, emb: pd.DataFrame, title: str, save_to: pathlib.Path):
    try:
        import umap
    except Exception as e:
        print(f"[warn] UMAP not available: {e}")
        return
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2, random_state=42)
    X2 = reducer.fit_transform(emb.values)
    entropy = softmax_entropy(proba.values)
    df2 = pd.DataFrame({"x": X2[:, 0], "y": X2[:, 1], "entropy": entropy}, index=emb.index)
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(df2["x"], df2["y"], c=df2["entropy"], s=8, cmap="viridis")
    plt.colorbar(sc, label="Entropy")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_to, dpi=200)
    plt.close()


def top5_by_label(pred_df: pd.DataFrame, proba: pd.DataFrame) -> pd.DataFrame:
    classes = [c.replace("proba_", "") for c in proba.columns]
    proba_np = proba.values
    pred_idx = pred_df["subtype_pred"].map({c: i for i, c in enumerate(classes)}).values
    conf = proba_np[np.arange(len(proba_np)), pred_idx]
    df = pred_df.copy()
    df["confidence"] = conf
    rows = []
    for label, grp in df.groupby("subtype_pred"):
        rows.append(grp.nlargest(5, "confidence"))
    return pd.concat(rows, axis=0)


def build_html(cohort: str, out_dir: pathlib.Path, figs: List[pathlib.Path], tables: List[pathlib.Path]):
    html = ["<html><head><meta charset='utf-8'><title>External Report - " + cohort + "</title></head><body>"]
    html.append(f"<h1>External Report: {cohort}</h1>")
    html.append("<h2>Figures</h2><ul>")
    for f in figs:
        rel = f.relative_to(out_dir)
        html.append(f"<li><img src='{rel.as_posix()}' style='max-width:900px'></li>")
    html.append("</ul><h2>Tables</h2><ul>")
    for t in tables:
        relt = t.relative_to(out_dir)
        html.append(f"<li><a href='{relt.as_posix()}'>{relt.name}</a></li>")
    html.append("</ul></body></html>")
    (out_dir / "index.html").write_text("\n".join(html), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="Paths to evaluator output dirs")
    ap.add_argument("--outdir", required=True, help="Report output directory (e.g., reports/external/METABRIC)")
    args = ap.parse_args()

    runs = [pathlib.Path(r) for r in args.runs]
    outdir = pathlib.Path(args.outdir)
    ensure_dir(outdir)

    # Combined distribution panel
    n = len(runs)
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = np.array(axes).reshape(rows, cols)
    for i, r in enumerate(runs):
        pred = load_predictions(r)
        ax = axes[i // cols, i % cols]
        plot_distribution(ax, pred, f"{args.cohort} {r.name}")
    # Hide empty axes
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis('off')
    fig.tight_layout()
    panel_path = outdir / f"{args.cohort}_distributions_panel.png"
    fig.savefig(panel_path, dpi=200)
    plt.close(fig)

    figs = [panel_path]
    tables = []

    # Per-run advanced plots/tables
    for r in runs:
        pred = load_predictions(r)
        proba = load_probabilities(r)
        if proba is not None:
            # KDE of predicted confidence
            fig_kde, axk = plt.subplots(figsize=(6, 4))
            plot_kde_confidence(axk, proba, pred, f"{args.cohort} {r.name} confidence KDE")
            kde_path = outdir / f"{args.cohort}_{r.name}_confidence_kde.png"
            fig_kde.savefig(kde_path, dpi=200)
            plt.close(fig_kde)
            figs.append(kde_path)

            # Top-5 per predicted label
            top5 = top5_by_label(pred, proba)
            top5_path = outdir / f"{args.cohort}_{r.name}_top5.csv"
            top5.to_csv(top5_path, index=False)
            tables.append(top5_path)

            # Entropy histogram
            entropy = softmax_entropy(proba.values)
            fig_h, axh = plt.subplots(figsize=(6, 4))
            axh.hist(entropy, bins=30, alpha=0.9)
            axh.set_title(f"{args.cohort} {r.name} predictive entropy")
            axh.set_xlabel("Entropy")
            axh.set_ylabel("Samples")
            ent_path = outdir / f"{args.cohort}_{r.name}_entropy_hist.png"
            fig_h.savefig(ent_path, dpi=200)
            plt.close(fig_h)
            figs.append(ent_path)

        emb = load_embeddings(r)
        if emb is not None and proba is not None:
            umap_ent_path = outdir / f"{args.cohort}_{r.name}_umap_entropy.png"
            plot_umap_entropy(r, proba, emb, f"{args.cohort} {r.name} UMAP (entropy)", umap_ent_path)
            if umap_ent_path.exists():
                figs.append(umap_ent_path)

    build_html(args.cohort, outdir, figs, tables)
    print(f"Saved external report to {outdir / 'index.html'}")


if __name__ == "__main__":
    main()
