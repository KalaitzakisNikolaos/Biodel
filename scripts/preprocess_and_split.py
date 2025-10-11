"""Preprocess TCGA counts and create stratified splits for PAM50.

Steps:
- Load raw counts (genes x samples) and metadata with pam50_subtype.
- Rename counts columns from column_key -> TCGA sample_id using mapping CSV.
- Keep intersection with metadata samples having survival and subtype.
- Normalize to CPM then log1p.
- Filter genes by expression (CPM>=1 in >=20% samples) then keep top-N by variance.
- Save processed matrix (samples x genes), labels, and split assignment.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="data/raw/tcga_counts.tsv", help="Raw counts TSV (genes x samples)")
    ap.add_argument("--metadata", default="data/raw/tcga_metadata.csv", help="Metadata CSV with sample_id and pam50_subtype")
    ap.add_argument("--mapping", default="data/raw/file_sample_mapping_from_paths.csv", help="Mapping CSV with column_key->sample_submitter_id")
    ap.add_argument("--out-dir", default="data/processed", help="Output directory for processed data")
    ap.add_argument("--min_cpm", type=float, default=1.0, help="CPM threshold for expression filter")
    ap.add_argument("--min_prop", type=float, default=0.2, help="Proportion of samples meeting min_cpm to keep a gene")
    ap.add_argument("--max_genes", type=int, default=10000, help="Maximum number of genes to retain by variance after filtering")
    ap.add_argument("--test_size", type=float, default=0.15, help="Test set proportion")
    ap.add_argument("--val_size", type=float, default=0.15, help="Validation set proportion")
    ap.add_argument("--random_state", type=int, default=42)
    return ap.parse_args()


def rename_columns_with_mapping(counts: pd.DataFrame, mapping_df: pd.DataFrame) -> pd.DataFrame:
    if "column_key" not in mapping_df.columns or "sample_submitter_id" not in mapping_df.columns:
        return counts
    colmap = dict(zip(mapping_df["column_key"].astype(str), mapping_df["sample_submitter_id"].astype(str)))
    new_cols = [colmap.get(c, c) for c in counts.columns]
    counts.columns = new_cols
    return counts


def counts_to_cpm_log1p(counts: pd.DataFrame) -> pd.DataFrame:
    # counts: genes x samples
    lib_sizes = counts.sum(axis=0).replace(0, np.nan)
    cpm = counts.divide(lib_sizes, axis=1) * 1e6
    cpm = cpm.fillna(0.0)
    logcpm = np.log1p(cpm)
    return logcpm


def filter_genes(logcpm: pd.DataFrame, min_cpm: float, min_prop: float, max_genes: int) -> pd.DataFrame:
    # Convert back to CPM threshold in log space: log1p(CPM) >= log1p(min_cpm)
    thr = np.log1p(min_cpm)
    mask = (logcpm >= thr).mean(axis=1) >= min_prop
    kept = logcpm.loc[mask]
    if kept.shape[0] > max_genes:
        vars_ = kept.var(axis=1)
        top_idx = vars_.nlargest(max_genes).index
        kept = kept.loc[top_idx]
    return kept


def make_splits(y: pd.Series, test_size: float, val_size: float, random_state: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # First split off test
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    idx = np.arange(len(y))
    trainval_idx, test_idx = next(splitter.split(idx, y))
    # Split train vs val from trainval
    y_trainval = y.iloc[trainval_idx]
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=random_state)
    train_idx_rel, val_idx_rel = next(splitter2.split(trainval_idx, y_trainval))
    train_idx = trainval_idx[train_idx_rel]
    val_idx = trainval_idx[val_idx_rel]
    return train_idx, val_idx, test_idx


def main():
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load inputs
    counts = pd.read_csv(args.counts, sep="\t", index_col=0)
    meta = pd.read_csv(args.metadata)
    mapping = pd.read_csv(args.mapping)

    # Rename columns to TCGA sample IDs
    counts = rename_columns_with_mapping(counts, mapping)

    # Keep samples with labels
    meta = meta.dropna(subset=["pam50_subtype"]).copy()
    sample_ids = meta["sample_id"].astype(str)
    common = sample_ids[sample_ids.isin(counts.columns)]
    if common.empty:
        raise RuntimeError("No sample_id from metadata found in counts columns after renaming.")

    counts_sub = counts.loc[:, common]
    # Normalize
    logcpm = counts_to_cpm_log1p(counts_sub)
    # Filter genes
    logcpm_f = filter_genes(logcpm, args.min_cpm, args.min_prop, args.max_genes)
    # Transpose to samples x genes
    X = logcpm_f.T.astype(np.float32)
    # Align y
    meta_idx = meta.set_index("sample_id").loc[X.index]
    y = meta_idx["pam50_subtype"].astype(str)

    # Splits
    train_idx, val_idx, test_idx = make_splits(y, args.test_size, args.val_size, args.random_state)
    split = pd.Series(index=X.index, data="train")
    split.iloc[val_idx] = "val"
    split.iloc[test_idx] = "test"

    # Save
    X_path = out_dir / "X.parquet"
    X_csv_path = out_dir / "X.csv"
    y_path = out_dir / "y.csv"
    split_path = out_dir / "splits.csv"
    summary_path = out_dir / "preprocess_summary.json"

    # Prefer Parquet; fallback to CSV if engine not available
    wrote_parquet = False
    try:
        X.to_parquet(X_path, index=True)
        wrote_parquet = True
    except Exception as e:
        print(f"[warn] Could not write Parquet ({e}); falling back to CSV at {X_csv_path}")
        X.to_csv(X_csv_path, index=True)
    y.to_csv(y_path, index=True, header=["pam50_subtype"])
    split.to_csv(split_path, index=True, header=["split"])
    summary = {
        "n_samples": int(X.shape[0]),
        "n_genes": int(X.shape[1]),
        "class_counts": y.value_counts().to_dict(),
        "split_counts": split.value_counts().to_dict(),
        "min_cpm": args.min_cpm,
        "min_prop": args.min_prop,
        "max_genes": args.max_genes,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    if wrote_parquet:
        print(f"Saved X: {X_path}")
    else:
        print(f"Saved X (CSV): {X_csv_path}")
    print(f"Saved y: {y_path}\nSaved splits: {split_path}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
