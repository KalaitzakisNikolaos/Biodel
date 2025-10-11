"""Plot UMAP of VAE embeddings.

Reads embeddings.parquet and labels CSV, aligns by index, runs UMAP,
and saves a scatter plot colored by label column.
"""
from __future__ import annotations
import argparse
import pathlib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import umap


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True, help="Path to embeddings.parquet")
    ap.add_argument("--labels", required=True, help="Path to labels CSV")
    ap.add_argument("--label-col", default="pam50_subtype")
    ap.add_argument("--outdir", default="reports/vae_embeddings")
    return ap.parse_args()


def main():
    args = parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    Z = pd.read_parquet(args.embeddings)  # index = samples
    y = pd.read_csv(args.labels, index_col=0)[args.label_col].astype(str)
    common = Z.index.intersection(y.index)
    Z = Z.loc[common]
    y = y.loc[common]

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=42)
    U = reducer.fit_transform(Z.values)

    df_plot = pd.DataFrame({"u1": U[:, 0], "u2": U[:, 1], "label": y.values}, index=Z.index)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_plot, x="u1", y="u2", hue="label", s=18, linewidth=0, alpha=0.8)
    plt.title("UMAP of VAE embeddings")
    plt.tight_layout()
    plt.savefig(outdir / "vae_umap.png", dpi=200)
    plt.savefig(outdir / "vae_umap.pdf")
    plt.close()

    df_plot.to_csv(outdir / "vae_umap_coords.csv")
    print(f"Saved UMAP plot and coords to {outdir}")


if __name__ == "__main__":
    main()
