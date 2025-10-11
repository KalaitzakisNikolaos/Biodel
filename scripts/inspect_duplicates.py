from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed_symbol_upper", help="Directory with X.parquet|X.csv")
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
    X = load_X(Path(args.in_dir))
    print("X shape", X.shape)
    print("duplicate gene columns", int(pd.Index(X.columns).duplicated().sum()))
    print("duplicate sample index", int(pd.Index(X.index).duplicated().sum()))
    # Apply same cleaning as pathway scoring
    cols = []
    for c in X.columns:
        s = str(c).strip().upper()
        if s in {"NA", "NAN", ".", "-", ""}:
            s = None
        cols.append(s)
    X.columns = cols
    X = X.loc[:, [c is not None for c in X.columns]]
    print("post-clean duplicate gene columns", int(pd.Index(X.columns).duplicated().sum()))
    expr = X.T
    print("expr shape (genes x samples)", expr.shape)
    print("expr duplicate gene index", int(pd.Index(expr.index).duplicated().sum()))
    print("expr duplicate sample columns", int(pd.Index(expr.columns).duplicated().sum()))


if __name__ == "__main__":
    main()
