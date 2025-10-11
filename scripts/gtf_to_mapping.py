"""Create Ensembl→Symbol mapping CSV from a GTF annotation file.

Usage:
  python scripts/gtf_to_mapping.py --gtf path\to\gencode.gtf --out data\ensembl_symbol_mapping.csv

Output CSV columns: ensembl_id,symbol
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtf", required=True, help="Path to GTF annotation file (e.g., Gencode)")
    ap.add_argument("--out", required=True, help="Output CSV path for mapping")
    return ap.parse_args()


def extract_attrs(attr_field: str) -> dict:
    d = {}
    for kv in attr_field.strip().split(";"):
        kv = kv.strip()
        if not kv:
            continue
        parts = kv.split(" ", 1)
        if len(parts) != 2:
            continue
        k, v = parts
        d[k] = v.strip('"')
    return d


def main():
    args = parse_args()
    gtf = Path(args.gtf)
    out = Path(args.out)

    seen = set()
    with gtf.open("r", encoding="utf-8", errors="ignore") as fin, out.open("w", encoding="utf-8") as fout:
        fout.write("ensembl_id,symbol\n")
        for line in fin:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature_type = parts[2]
            if feature_type != "gene":
                continue
            attrs = extract_attrs(parts[8])
            gene_id = attrs.get("gene_id")
            gene_name = attrs.get("gene_name")
            if not gene_id or not gene_name:
                continue
            gene_id = gene_id.split(".")[0]
            if gene_id in seen:
                continue
            seen.add(gene_id)
            fout.write(f"{gene_id},{gene_name}\n")

    print(f"Wrote mapping with {len(seen)} entries to {out}")


if __name__ == "__main__":
    main()
