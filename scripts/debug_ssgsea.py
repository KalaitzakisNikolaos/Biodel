from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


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
    import gseapy as gp

    in_dir = Path("data/processed_symbol_upper")
    X = load_X(in_dir)
    # Clean & dedup columns
    cols = []
    for c in X.columns:
        s = str(c).strip().upper()
        if s in {"NA", "NAN", ".", "-", ""}:
            s = None
        cols.append(s)
    X.columns = cols
    X = X.loc[:, [c is not None for c in X.columns]]
    if not pd.Index(X.columns).is_unique:
        X = X.T.groupby(level=0).mean().T
    if not pd.Index(X.index).is_unique:
        X = X.groupby(level=0).mean()

    expr = X.T

    gs = gp.get_library(name="MSigDB_Hallmark_2020")
    genes = set(expr.index)
    gs_filt = {k: [g.upper() for g in v if g.upper() in genes] for k, v in gs.items()}
    gs_filt = {k: v for k, v in gs_filt.items() if len(v) >= 10}
    print("expr shape", expr.shape, "gene sets", len(gs_filt))
    res = gp.ssgsea(data=expr, gene_sets=gs_filt, outdir=None, scale=False, threads=1, permutation_num=0)
    df = res.res2d
    print("res2d shape", df.shape)
    print("res2d columns", list(df.columns)[:10])
    print("res2d index name", df.index.name)
    print("res2d head:\n", df.head(5))


if __name__ == "__main__":
    main()
