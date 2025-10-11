"""Infer PAM50 subtypes from expression counts (fallback when official labels unavailable).

Approach:
 1. Load merged counts matrix (genes x samples) produced by merge_counts.py.
 2. Build Ensembl ID -> gene symbol mapping by reading one raw STAR augmented file
    (we look for any *rna_seq.augmented_star_gene_counts.tsv under raw-dir).
 3. Convert counts to CPM then log2(CPM+1).
 4. Extract PAM50 gene list (plus a few marker sets) using gene symbols.
 5. Z-score genes across samples.
 6. Run KMeans(n_clusters=5) on the z-scored PAM50 gene expression.
 7. Score each cluster on marker panels (luminal, proliferation, basal, her2, normal-like).
 8. Assign cluster labels using heuristic rules:
       - Highest basal score -> Basal
       - Highest her2 score among remaining -> Her2
       - Among remaining clusters with highest luminal score: split into LumA vs LumB by proliferation
         (lower proliferation -> LumA, higher -> LumB)
       - Any leftover cluster -> Normal
 9. Output a TSV with columns: sample_id, subtype_abbrev (LumA, LumB, Basal, Her2, Normal)

Disclaimer: This is an approximate, unsupervised heuristic and will not exactly reproduce
published PAM50 calls. It is sufficient for pipeline development until official labels are obtained.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import re
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

PAM50_GENES = {
    # Standard PAM50 list (symbols)
    "ACTR3B","ANLN","BAG1","BCL2","BIRC5","BLVRA","CCNB1","CDC20","CDC6","CDH3","CENPF","CEP55","CXXC5","EGFR","ERBB2","ESR1","EXO1","FGFR4","FOXA1","FOXC1","GPR160","GRB7","KIAA0101","KIF2C","KRT14","KRT17","KRT5","MAPT","MELK","MIA","MKI67","MLPH","MYBL2","MYC","NAT1","ORC6","PGR","PHGDH","PTTG1","RRM2","SFRP1","UBE2C","TYMS","KRT6B","GATA3","KIF11","TMSB15A","KRT8","KRT18","RRM1"
}

# Marker panels (subset) for scoring clusters
LUMINAL_MARKERS = ["ESR1","PGR","FOXA1","GATA3","BCL2","MLPH","NAT1"]
PROLIF_MARKERS = ["MKI67","CCNB1","UBE2C","BIRC5","CDC20","PTTG1"]
BASAL_MARKERS = ["KRT5","KRT14","KRT17","KRT6B","EGFR"]
HER2_MARKERS = ["ERBB2","GRB7","FGFR4"]
NORMAL_MARKERS = ["SFRP1","MIA","ACTR3B"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True, help="Merged counts TSV (genes x samples)")
    ap.add_argument("--raw-dir", default="data/raw", help="Directory containing at least one raw STAR file for mapping")
    ap.add_argument("--out", default="data/raw/pam50_tcga_brca.tsv", help="Output inferred PAM50 file")
    ap.add_argument("--max-raw-files", type=int, default=3, help="Max raw STAR files to scan for gene symbol mapping")
    return ap.parse_args()


RAW_FILE_PATTERN = re.compile(r"rna_seq\.augmented_star_gene_counts\.tsv$")


def build_gene_symbol_mapping(raw_dir: pathlib.Path, max_files: int) -> dict[str, str]:
    mapping: dict[str, str] = {}
    count = 0
    for path in raw_dir.rglob("*.rna_seq.augmented_star_gene_counts.tsv"):
        try:
            df = pd.read_csv(path, sep="\t", comment="#", usecols=["gene_id","gene_name"], nrows=70000)
        except Exception:
            continue
        for gid, gname in zip(df["gene_id"], df["gene_name"]):
            if isinstance(gid, str):
                base_id = gid.split(".")[0]
                if base_id not in mapping and isinstance(gname, str) and gname:
                    mapping[base_id] = gname.strip()
        count += 1
        if count >= max_files:
            break
    if not mapping:
        raise RuntimeError("Failed to build gene symbol mapping from raw STAR files.")
    return mapping


def counts_to_logcpm(counts: pd.DataFrame) -> pd.DataFrame:
    lib_sizes = counts.sum(axis=0)
    cpm = (counts / lib_sizes) * 1e6
    return np.log2(cpm + 1.0)


def aggregate_by_symbol(counts: pd.DataFrame, mapping: dict[str,str]) -> pd.DataFrame:
    # counts rows are Ensembl IDs (version stripped). Map to symbols and aggregate (mean) when duplicates.
    symbols = [mapping.get(gid, None) for gid in counts.index]
    df = counts.copy()
    df["_symbol"] = symbols
    df = df[~df["_symbol"].isna()]
    grouped = df.groupby("_symbol").mean(numeric_only=True)
    return grouped


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=1).values.reshape(-1,1)) / (df.std(axis=1).replace(0,np.nan).values.reshape(-1,1))


def panel_score(matrix: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [g for g in genes if g in matrix.index]
    if not present:
        return pd.Series(0, index=matrix.columns)
    return matrix.loc[present].mean(axis=0)


def assign_clusters(zmat: pd.DataFrame, labels: np.ndarray) -> dict[str,str]:
    # Compute cluster-level marker scores
    df = zmat.copy()
    df.columns = labels  # temporarily map sample->cluster label
    # For scoring we want sample-level scores first then aggregate
    sample_scores = {
        "luminal": panel_score(zmat, LUMINAL_MARKERS),
        "prolif": panel_score(zmat, PROLIF_MARKERS),
        "basal": panel_score(zmat, BASAL_MARKERS),
        "her2": panel_score(zmat, HER2_MARKERS),
        "normal": panel_score(zmat, NORMAL_MARKERS),
    }
    cluster_scores = {}
    for cl in sorted(set(labels)):
        idx = [i for i,c in enumerate(labels) if c==cl]
        cols = zmat.columns[idx]
        cluster_scores[cl] = {k: v[cols].mean() for k,v in sample_scores.items()}

    # Determine assignments order
    assigned: dict[int,str] = {}
    # Basal
    basal_cl = max(cluster_scores, key=lambda c: cluster_scores[c]["basal"])
    assigned[basal_cl] = "Basal"
    # HER2
    remaining = [c for c in cluster_scores if c not in assigned]
    her2_cl = max(remaining, key=lambda c: cluster_scores[c]["her2"])
    assigned[her2_cl] = "Her2"
    # Luminal clusters (remaining)
    remaining = [c for c in cluster_scores if c not in assigned]
    # Sort by luminal score
    remaining_sorted = sorted(remaining, key=lambda c: cluster_scores[c]["luminal"], reverse=True)
    if remaining_sorted:
        # Decide LumA vs LumB by proliferation among top 2 luminal-like clusters
        if len(remaining_sorted) >= 2:
            top1, top2 = remaining_sorted[0], remaining_sorted[1]
            # Higher proliferation -> LumB
            if cluster_scores[top1]["prolif"] >= cluster_scores[top2]["prolif"]:
                assigned[top1] = "LumB"
                assigned[top2] = "LumA"
            else:
                assigned[top1] = "LumA"
                assigned[top2] = "LumB"
        else:
            only = remaining_sorted[0]
            assigned[only] = "LumA"  # fallback
    # Any leftover -> Normal
    for c in cluster_scores:
        if c not in assigned:
            assigned[c] = "Normal"
    # Build sample assignments
    sample_subtypes = {}
    for sample, cl in zip(zmat.columns, labels):
        sample_subtypes[sample] = assigned[cl]
    return sample_subtypes


def main():
    args = parse_args()
    counts_path = pathlib.Path(args.counts)
    raw_dir = pathlib.Path(args.raw_dir)
    if not counts_path.exists():
        print(f"Counts file not found: {counts_path}", file=sys.stderr)
        sys.exit(1)

    print("Loading counts matrix...")
    counts = pd.read_csv(counts_path, sep="\t", index_col=0)
    print(f"Counts shape: {counts.shape}")

    print("Building gene symbol mapping from raw STAR files...")
    mapping = build_gene_symbol_mapping(raw_dir, args.max_raw_files)
    print(f"Mapping size: {len(mapping)}")

    # Ensure gene IDs stripped of version like merge script did
    counts.index = [gid.split(".")[0] for gid in counts.index]

    print("Converting to log2(CPM+1)...")
    logcpm = counts_to_logcpm(counts)

    print("Aggregating by gene symbol...")
    expr_symbol = aggregate_by_symbol(logcpm, mapping)
    # Keep only PAM50 genes present
    present_genes = sorted(list(PAM50_GENES & set(expr_symbol.index)))
    if len(present_genes) < 30:
        print(f"Warning: Only {len(present_genes)} PAM50 genes present; results may be poor.")
    expr_pam50 = expr_symbol.loc[present_genes]

    print("Z-scoring genes...")
    zmat = expr_pam50.apply(lambda x: (x - x.mean()) / (x.std() if x.std() else 1), axis=1)

    print("Clustering (KMeans k=5)...")
    km = KMeans(n_clusters=5, random_state=42, n_init=20)
    labels = km.fit_predict(zmat.T)

    print("Assigning heuristic subtype labels...")
    subtype_map = assign_clusters(zmat, labels)

    out_path = pathlib.Path(args.out)
    rows = [(sid, st) for sid, st in subtype_map.items()]
    df_out = pd.DataFrame(rows, columns=["sample_id", "raw_subtype"])
    df_out.to_csv(out_path, sep="\t", index=False, header=False)
    print(f"Wrote inferred PAM50 labels for {len(df_out)} samples to {out_path}")
    print("Subtype counts:\n", df_out["raw_subtype"].value_counts())


if __name__ == "__main__":
    main()
