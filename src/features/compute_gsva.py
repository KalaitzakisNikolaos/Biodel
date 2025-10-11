"""Compute pathway activity scores (GSVA / ssGSEA) skeleton.

Requires gseapy.
Input: expression matrix (genes x samples) AFTER normalization & log transform.
Output: pathway score matrix (pathways x samples) stored in parquet.

Notes:
- For Hallmark gene sets: gseapy.get_library_name() then gseapy.get_library().
- Consider caching gene sets locally for reproducibility.
- Keep track of version of MSigDB used (store in a side JSON).
"""
from __future__ import annotations
import argparse
import pathlib
import json
import pandas as pd
import gseapy as gp


def load_expression(path: str) -> pd.DataFrame:
    # Auto-separator detection (parquet preferred for speed)
    p = pathlib.Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, sep=None, engine="python", index_col=0)


def fetch_gene_sets(library: str, min_size: int, max_size: int) -> dict:
    lib = gp.get_library(name=library, organism="Human")
    filtered = {k: v for k, v in lib.items() if min_size <= len(v) <= max_size}
    return filtered


def run_gsva(expr: pd.DataFrame, gene_sets: dict, method: str) -> pd.DataFrame:
    # gseapy ssgsea algorithm (GSVA-like). For true GSVA style you might need R; here we approximate with ssGSEA.
    enrichment = gp.ssgsea(data=expr, gene_sets=gene_sets, sample_norm_method="rank", outdir=None, processes=4)
    scores = enrichment.res2d.pivot(index="Term", columns="Sample", values="NES")  # normalized enrichment scores
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expression", required=True, help="Path to expression matrix genes x samples (parquet/TSV)")
    ap.add_argument("--output", default="data/processed/pathway_scores.parquet")
    ap.add_argument("--library", default="Hallmark", help="MSigDB collection name (Hallmark, KEGG, Reactome, etc.)")
    ap.add_argument("--min-size", type=int, default=10)
    ap.add_argument("--max-size", type=int, default=500)
    ap.add_argument("--method", default="ssgsea", choices=["ssgsea"])  # placeholder for future methods
    args = ap.parse_args()

    expr = load_expression(args.expression)
    gene_sets = fetch_gene_sets(args.library, args.min_size, args.max_size)
    scores = run_gsva(expr, gene_sets, args.method)

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out_path)

    meta = {
        "library": args.library,
        "method": args.method,
        "n_pathways": scores.shape[0],
        "min_size": args.min_size,
        "max_size": args.max_size
    }
    (out_path.parent / "pathway_scores_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Saved pathway scores to {out_path} with shape {scores.shape}")


if __name__ == "__main__":
    main()
