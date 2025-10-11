"""Build Ensembl→Symbol mapping from a STAR augmented gene counts TSV.

This avoids requiring a GTF by extracting mapping from one of your raw STAR
output files that already include both `gene_id` and `gene_name` columns.

Usage:
  python scripts/build_mapping_from_star_counts.py \
      --source data/raw \
      --pattern *augmented_star_gene_counts.tsv \
      --out data/ensembl_symbol_mapping.csv

Output CSV columns: ensembl_id,symbol
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/raw", help="Root folder to search for STAR TSVs (recursive)")
    ap.add_argument(
        "--pattern",
        default="*augmented_star_gene_counts.tsv",
        help="Glob pattern to locate STAR augmented count files",
    )
    ap.add_argument("--out", default="data/ensembl_symbol_mapping.csv", help="Where to write mapping CSV")
    ap.add_argument("--max-search", type=int, default=1000, help="Max files to scan before stopping (0 for unlimited)")
    return ap.parse_args()


def find_first_file(root: Path, pattern: str, max_search: int) -> Optional[Path]:
    count = 0
    for p in root.rglob(pattern):
        count += 1
        return p
        if max_search and count >= max_search:
            break
    return None


def main():
    args = parse_args()
    root = Path(args.source)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    tsv = find_first_file(root, args.pattern, args.max_search)
    if tsv is None:
        raise FileNotFoundError(f"No files found under {root} with pattern {args.pattern}")

    # Read TSV, skipping comment lines (e.g. '# gene-model: GENCODE v36')
    df = pd.read_csv(tsv, sep="\t", comment="#", low_memory=False)
    if df.empty:
        raise RuntimeError(f"Empty file: {tsv}")

    # Identify columns
    cols_lower = {c.lower(): c for c in df.columns}
    gene_col = cols_lower.get("gene_id", df.columns[0])
    name_col = cols_lower.get("gene_name", df.columns[1] if df.shape[1] > 1 else df.columns[0])

    genes = df[gene_col].astype(str)
    # Drop technical summary rows: either start with '__' or 'N_'
    mask = ~genes.str.startswith("__") & ~genes.str.startswith("N_")
    genes = genes[mask]
    names = df.loc[mask, name_col].astype(str)

    # Strip version suffix from Ensembl IDs
    gene_ids = genes.str.replace(r"\.\d+$", "", regex=True)

    # Build mapping and drop duplicates (keep first occurrence)
    map_df = pd.DataFrame({"ensembl_id": gene_ids, "symbol": names}).drop_duplicates("ensembl_id")

    map_df.to_csv(out, index=False)
    print(f"Wrote mapping with {len(map_df)} entries from {tsv} -> {out}")


if __name__ == "__main__":
    main()
