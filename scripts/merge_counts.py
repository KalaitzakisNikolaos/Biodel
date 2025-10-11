"""Merge per-sample STAR (or HTSeq) gene count TSV files into a single matrix.

Usage (example):
  python scripts/merge_counts.py \
      --source data/raw \
      --pattern *_gene_counts.tsv \
      --out data/raw/tcga_counts.tsv \
      --provenance data/raw/provenance_counts.json

Assumptions:
- Each file contains a first column with gene identifiers (Ensembl IDs) and one or more count columns.
- We pick the column named 'unstranded' if present, else the last column.
- Summary rows starting with '__' are dropped.
- Ensembl version suffixes (e.g. .13) can be stripped with --strip-version.

Outputs:
- Wide matrix: genes x samples (TSV)
- Provenance JSON with sample list, number of genes retained, etc.
"""
from __future__ import annotations
import argparse
import pathlib
import json
import re
import sys
from typing import List
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Root directory containing per-sample count folders/files")
    ap.add_argument("--pattern", default="*_gene_counts.tsv", help="Glob pattern (recursive) for count files")
    ap.add_argument("--out", required=True, help="Output merged TSV path")
    ap.add_argument("--provenance", default=None, help="Optional provenance JSON output path")
    ap.add_argument(
        "--strip-version",
        action="store_true",
        help="Strip Ensembl version suffix (.<digit>+, e.g. ENSG000001234.13)",
    )
    ap.add_argument("--max-files", type=int, default=None, help="Optional limit for debugging")
    ap.add_argument("--threads", type=int, default=4, help="Parallel file read threads")
    return ap.parse_args()


def detect_sample_id(path: pathlib.Path) -> str:
    """Derive a sample ID from the parent directory or filename."""
    # Often the parent directory is a UUID; need submitter ID from metadata later.
    # For now we use the filename stem without extensions before first dot.
    stem = path.name
    # Remove trailing known suffix pieces
    # Example: 2e64abe2-..._rna_seq_augmented_star_gene_counts.tsv
    sample_id = stem.split(".")[0]
    return sample_id


def read_counts(path: pathlib.Path, strip_version: bool) -> pd.Series:
    """Read a single STAR augmented gene counts file robustly.

    Handles comment header lines beginning with '#', drops technical summary
    rows (both '__' and 'N_' prefixed), and coerces the chosen count column to
    integer (filling non-numeric with 0).
    """
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            comment="#",  # skip lines like '# gene-model: GENCODE v36'
            low_memory=False,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}")

    if df.empty:
        raise RuntimeError(f"Empty file: {path}")

    # Identify gene column (prefer gene_id, else first starting with gene, else first col)
    preferred_gene_cols = [c for c in df.columns if c.lower() == "gene_id"]
    if preferred_gene_cols:
        gene_col = preferred_gene_cols[0]
    else:
        gene_col_candidates = [c for c in df.columns if c.lower().startswith("gene")] or [df.columns[0]]
        gene_col = gene_col_candidates[0]

    # Pick counts column preference order
    preferred = ["unstranded", "counts", "value"]
    count_col = None
    for cand in preferred:
        if cand in df.columns:
            count_col = cand
            break
    if count_col is None:
        # fallback to last numeric-looking column
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        count_col = numeric_cols[-1] if numeric_cols else df.columns[-1]

    genes = df[gene_col].astype(str)
    if strip_version:
        genes = genes.str.replace(r"\.\d+$", "", regex=True)

    # Drop technical summary rows: either start with '__' or 'N_' (STAR summary)
    mask = ~genes.str.startswith("__") & ~genes.str.startswith("N_")
    genes = genes[mask]
    counts = df.loc[mask, count_col]

    # Coerce to numeric (some rows may have been misaligned; treat as 0)
    counts = pd.to_numeric(counts, errors="coerce").fillna(0).astype(int)
    counts.index = genes
    return counts


def main():
    args = parse_args()
    source = pathlib.Path(args.source)
    files = sorted(source.rglob(args.pattern))
    if not files:
        print(f"No files found under {source} with pattern {args.pattern}", file=sys.stderr)
        sys.exit(1)
    if args.max_files:
        files = files[: args.max_files]

    print(f"Discovered {len(files)} files. Reading with {args.threads} threads...")

    series_list: List[pd.Series] = []
    sample_ids: List[str] = []

    def _load(p: pathlib.Path):
        s = read_counts(p, args.strip_version)
        sid = detect_sample_id(p)
        return sid, s

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futures = {ex.submit(_load, f): f for f in files}
        for fut in as_completed(futures):
            f = futures[fut]
            try:
                sid, s = fut.result()
            except Exception as e:
                print(f"Error reading {f}: {e}", file=sys.stderr)
                continue
            series_list.append(s)
            sample_ids.append(sid)

    if not series_list:
        print("No successful file reads.", file=sys.stderr)
        sys.exit(1)

    # Align on union of genes; outer join then fillna(0)
    merged = pd.concat(series_list, axis=1)
    merged.columns = sample_ids
    # Convert to int (fillna with 0 first)
    merged = merged.fillna(0).astype(int)

    # Basic sanity stats
    n_genes, n_samples = merged.shape
    print(f"Merged matrix shape: {n_genes} genes x {n_samples} samples")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, sep="\t")
    print(f"Saved merged counts to {out_path}")

    if args.provenance:
        prov = {
            "n_files": len(files),
            "n_samples": n_samples,
            "n_genes": n_genes,
            "pattern": args.pattern,
            "strip_version": args.strip_version,
        }
        pathlib.Path(args.provenance).write_text(json.dumps(prov, indent=2))
        print(f"Wrote provenance to {args.provenance}")


if __name__ == "__main__":
    main()
