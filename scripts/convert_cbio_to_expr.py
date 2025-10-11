"""Convert cBioPortal expression matrix to samples x genes CSV (expr.csv).

Usage (PowerShell):
  python scripts/convert_cbio_to_expr.py --input "data\external\METABRIC\data_expression.tsv" \
        --output "data\external\METABRIC\expr.csv"

This script:
- Reads TSV/CSV from cBioPortal with gene symbols (e.g., Hugo_Symbol) and sample columns
- Auto-detects orientation (genes x samples vs samples x genes) and transposes to samples x genes
- Uppercases gene symbols, deduplicates by mean
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Optional

import pandas as pd


def read_table(path: pathlib.Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    sep = "\t" if ext in {".tsv", ".txt"} else ","
    # Many cBio files have comments starting with '#'
    df = pd.read_csv(path, sep=sep, comment="#", low_memory=False)
    return df


def to_samples_by_genes(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    # Common gene symbol columns
    gene_col: Optional[str] = None
    for cand in ["hugo_symbol", "gene", "gene_symbol", "genesymbol"]:
        if cand in cols:
            gene_col = cols[cand]
            break
    if gene_col is not None:
        # genes x samples -> set index and drop non-expression columns if present
        df = df.set_index(gene_col)
        for drop_col in ["entrez_gene_id", "cytoband", "gene_id"]:
            if drop_col in {c.lower(): c for c in df.columns}:
                real = {c.lower(): c for c in df.columns}[drop_col]
                df = df.drop(columns=[real])
        df = df.T
    else:
        # Assume samples x genes already; ensure first column isn't metadata id
        # If first col looks like a gene symbol header (unlikely), transpose
        pass

    # Normalize: uppercase gene symbols, deduplicate by mean
    df.columns = [str(c).upper().strip() for c in df.columns]
    df = df.groupby(level=0, axis=1).mean()
    # Ensure sample_id is string index
    df.index = df.index.astype(str)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to cBioPortal TSV/CSV expression file")
    ap.add_argument("--output", required=True, help="Where to write samples x genes CSV")
    args = ap.parse_args()

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = read_table(in_path)
    if df_raw.shape[1] < 5:
        print(f"[error] Input has too few columns: {df_raw.shape}. Is this the clinical file?", file=sys.stderr)
        sys.exit(2)
    df_expr = to_samples_by_genes(df_raw)
    df_expr.to_csv(out_path)
    print(f"Wrote samples x genes CSV to {out_path} with shape {df_expr.shape}")


if __name__ == "__main__":
    main()
