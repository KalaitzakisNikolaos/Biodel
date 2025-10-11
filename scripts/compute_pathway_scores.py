"""Compute pathway-level scores (Hallmark) from gene expression.

Attempts ssGSEA using gseapy; falls back to mean z-scored expression per pathway
if ssGSEA or library fetch is unavailable. Saves a samples x pathways matrix.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with X.parquet|X.csv")
    ap.add_argument("--out-dir", default="data/processed_pathways", help="Where to write pathway features")
    ap.add_argument("--method", choices=["ssgsea", "meanz"], default="ssgsea")
    ap.add_argument("--library", default="hallmark", help="'hallmark' (download) or path to .gmt file")
    ap.add_argument("--min_genes", type=int, default=10, help="Drop pathways with < min_genes matched")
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


def load_gene_sets(library: str) -> Dict[str, List[str]]:
    # If a file, parse GMT; else fetch via gseapy for hallmark
    path = Path(library)
    if path.exists():
        return parse_gmt(path)
    if library.lower() == "hallmark":
        try:
            import gseapy as gp
            for name in ["MSigDB_Hallmark_2020", "MSigDB_Hallmark_2023", "MSigDB_Hallmark_2024"]:
                try:
                    gs = gp.get_library(name=name)
                    if isinstance(gs, dict) and gs:
                        return gs
                except Exception:
                    continue
        except Exception:
            pass
    raise RuntimeError("Unable to load gene sets; provide a local .gmt via --library.")


def parse_gmt(path: Path) -> Dict[str, List[str]]:
    gs: Dict[str, List[str]] = {}
    with path.open() as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0]
                genes = [g.strip() for g in parts[2:] if g.strip()]
                gs[name] = genes
    return gs


def compute_meanz(X: pd.DataFrame, gene_sets: Dict[str, List[str]], min_genes: int) -> pd.DataFrame:
    # Z-score genes across samples, then mean per set
    Z = (X - X.mean(axis=0)) / (X.std(axis=0).replace(0, 1.0))
    scores = {}
    genes = set(X.columns)
    for name, gset in gene_sets.items():
        hit = list(genes.intersection(gset))
        if len(hit) >= min_genes:
            scores[name] = Z[hit].mean(axis=1)
    if not scores:
        raise RuntimeError("No pathways passed min_genes; check gene naming or set a lower --min_genes.")
    return pd.DataFrame(scores, index=X.index)


def compute_ssgsea(X: pd.DataFrame, gene_sets: Dict[str, List[str]], min_genes: int) -> pd.DataFrame:
    # gseapy expects genes x samples; our X is samples x genes
    try:
        import gseapy as gp
    except Exception as e:
        raise RuntimeError(f"gseapy not available for ssGSEA: {e}")

    # Filter gene sets by available genes
    genes = set(X.columns)
    gs_filt = {k: [g for g in v if g in genes] for k, v in gene_sets.items()}
    gs_filt = {k: v for k, v in gs_filt.items() if len(v) >= min_genes}
    if not gs_filt:
        raise RuntimeError("No pathways passed min_genes after filtering; cannot run ssGSEA.")

    expr = X.T  # genes x samples
    # Ensure gene index is unique (required by gseapy/pandas orient='index')
    if not expr.index.is_unique:
        # Aggregate duplicate gene rows by mean to guarantee uniqueness
        expr = expr.groupby(level=0).mean()
    # As extra safety, drop any residual duplicates
    if not expr.index.is_unique:
        expr = expr.loc[~expr.index.duplicated(keep="first")]
    # Using outdir=None keeps results in memory (gseapy>=1.1)
    # Use threads (processes is deprecated)
    res = gp.ssgsea(data=expr, gene_sets=gs_filt, outdir=None, scale=False, threads=1, permutation_num=0)
    # res.res2d is a long DataFrame with columns: Name (sample), Term (pathway), ES, NES
    df_long = res.res2d
    value_col = "NES" if "NES" in df_long.columns else ("ES" if "ES" in df_long.columns else None)
    if value_col is None:
        raise RuntimeError("ssGSEA result missing ES/NES columns")
    pivot = df_long.pivot(index="Name", columns="Term", values=value_col)
    # Align to original sample order (after any duplicate aggregation)
    pivot = pivot.reindex(index=expr.columns)
    pivot.index.name = None
    pivot.columns.name = None
    return pivot


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    # Standardize gene symbol casing and clean for matching
    cols = []
    for c in X.columns:
        s = str(c).strip().upper()
        if s in {"NA", "NAN", ".", "-", ""}:
            s = None
        cols.append(s)
    # Apply and drop invalid columns
    X.columns = cols
    if any(c is None for c in X.columns):
        X = X.loc[:, [c is not None for c in X.columns]]
    # Ensure unique gene names after cleaning (some symbols may collapse)
    if not pd.Index(X.columns).is_unique:
        X = X.T.groupby(level=0).mean().T
    # Ensure unique sample IDs; if duplicates exist, aggregate by mean
    if not pd.Index(X.index).is_unique:
        X = X.groupby(level=0).mean()

    try:
        gene_sets = load_gene_sets(args.library)
    except Exception as e:
        print(f"[warn] {e}")
        if args.method == "ssgsea":
            print("[warn] Falling back to meanz scoring due to missing gene sets.")
            args.method = "meanz"
        gene_sets = {}

    if not gene_sets:
        raise RuntimeError("Gene sets unavailable; please provide a local Hallmark .gmt via --library.")

    # Normalize gene set gene symbols to uppercase to match X.columns
    gene_sets = {k: [g.upper() for g in v] for k, v in gene_sets.items()}

    if args.method == "ssgsea":
        try:
            P = compute_ssgsea(X, gene_sets, args.min_genes)
        except Exception as e:
            print(f"[warn] ssGSEA failed ({e}); falling back to meanz.")
            P = compute_meanz(X, gene_sets, args.min_genes)
    else:
        P = compute_meanz(X, gene_sets, args.min_genes)

    # Save pathways features next to labels/splits for reuse by trainer
    # Keep index as sample IDs
    # Prefer parquet; provide CSV too for convenience
    p_parquet = out_dir / "X.parquet"
    p_csv = out_dir / "X.csv"
    try:
        P.to_parquet(p_parquet)
    except Exception:
        P.to_csv(p_csv)

    # Also copy y and splits from in_dir for trainer reuse, deduplicating indices
    for name in ["y.csv", "splits.csv"]:
        src = in_dir / name
        dst = out_dir / name
        if src.exists():
            try:
                df = pd.read_csv(src, index_col=0)
                # De-duplicate indices by taking the first occurrence
                if not pd.Index(df.index).is_unique:
                    df = df[~df.index.duplicated(keep="first")]
                df.to_csv(dst)
            except Exception:
                # Fallback to raw copy if parsing fails
                dst.write_text(src.read_text())

    summary = {
        "n_samples": int(P.shape[0]),
        "n_pathways": int(P.shape[1]),
        "method": args.method,
        "min_genes": args.min_genes,
    }
    (out_dir / "pathways_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
