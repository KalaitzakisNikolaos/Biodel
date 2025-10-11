"""Map Ensembl gene IDs to HGNC symbols using a provided mapping file.

Input: data/processed/X.parquet (samples x Ensembl IDs) and a mapping CSV with columns [ensembl_id, symbol].
Output: data/processed_symbol/X.parquet with columns as symbols (aggregating duplicates by mean).

You can obtain a mapping file from Ensembl BioMart or use a small cached mapping if available.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with X.parquet|X.csv, y.csv, splits.csv")
    ap.add_argument("--mapping", required=True, help="CSV with columns: ensembl_id,symbol")
    ap.add_argument("--out-dir", default="data/processed_symbol", help="Where to write symbol-mapped matrix and copies of y/splits")
    ap.add_argument("--uppercase", action="store_true", help="Uppercase symbols (recommended to match MSigDB gene sets)")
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


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    map_df = pd.read_csv(args.mapping)
    if not set(["ensembl_id", "symbol"]).issubset(map_df.columns):
        raise ValueError("Mapping must have columns: ensembl_id,symbol")

    # Normalize Ensembl IDs (strip version suffix if present)
    def strip_ver(s: str) -> str:
        return str(s).split(".")[0]

    col2 = {c: strip_ver(c) for c in X.columns}
    X.columns = [col2[c] for c in X.columns]

    # Merge mapping
    m = dict(zip(map_df["ensembl_id"].astype(str), map_df["symbol"].astype(str)))
    symbols = [m.get(g, None) for g in X.columns]
    # Filter unmapped
    keep_mask = [s is not None and s != "" and s != "nan" for s in symbols]
    Xm = X.loc[:, keep_mask]
    symbols_kept = [s for s in symbols if s is not None and s != "" and s != "nan"]
    # Clean symbols
    if args.uppercase:
        symbols_kept = [str(s).upper() for s in symbols_kept]
    # Drop symbols that are suspicious (e.g., '-', 'NA', '.', '')
    cleaned = []
    for s in symbols_kept:
        s2 = str(s).strip()
        if s2 in {"NA", "NAN", ".", "-", ""}:
            cleaned.append(None)
        else:
            cleaned.append(s2)
    # Apply cleaned symbols
    Xm.columns = cleaned
    Xm = Xm.loc[:, [c is not None for c in Xm.columns]]

    # Aggregate duplicates by mean
    Xg = Xm.groupby(level=0, axis=1).mean()

    # Save
    try:
        Xg.to_parquet(out_dir / "X.parquet")
    except Exception:
        Xg.to_csv(out_dir / "X.csv")

    # Copy y and splits
    for name in ["y.csv", "splits.csv"]:
        src = in_dir / name
        dst = out_dir / name
        if src.exists():
            dst.write_text(src.read_text())

    print(f"Saved symbol-mapped matrix with {Xg.shape[1]} genes to {out_dir}")


if __name__ == "__main__":
    main()
