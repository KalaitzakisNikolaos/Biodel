"""Evaluate a trained model on an external expression dataset.

Features:
- Computes Hallmark pathway features via ssGSEA (or mean-z fallback)
- Aligns external feature columns to the training feature order (from coefficients.csv)
- Runs the trained pipeline (scaler + LR) to output predictions and probabilities
- Optionally computes metrics if labels are provided

Usage example:
python scripts/evaluate_external.py \
  --expr /path/to/external_expr.csv \
  --expr-format csv \
  --transpose \
  --model-dir outputs/elastic_net_pathways_ssgsea_en_broad \
  --out-dir outputs/external_eval_example \
  --method ssgsea \
  --labels-csv /path/to/external_labels.csv \
  --label-column pam50_subtype
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional

import joblib
import numpy as np
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="External expression matrix (CSV or Parquet)")
    ap.add_argument("--expr-format", choices=["auto", "csv", "parquet"], default="auto")
    ap.add_argument("--transpose", action="store_true", help="Transpose after loading (genes in rows -> columns)")
    ap.add_argument("--index-col", type=str, default=None, help="CSV index column name or 0-based index; default None")
    ap.add_argument("--model-dir", required=True, help="Trained model directory with model.joblib and coefficients.csv")
    ap.add_argument("--out-dir", required=True, help="Where to write predictions and metrics")
    ap.add_argument("--method", choices=["ssgsea", "meanz"], default="ssgsea")
    ap.add_argument("--library", default="hallmark", help="'hallmark' to fetch via gseapy or a path to local .gmt")
    ap.add_argument("--labels-csv", default=None, help="Optional labels CSV with columns [sample_id,<label-column>]")
    ap.add_argument("--label-column", default="pam50_subtype", help="Label column in labels CSV")
    ap.add_argument(
        "--save-pathways",
        action="store_true",
        help="If set, save the computed pathway feature matrix to out-dir for auditing",
    )
    return ap.parse_args()


def load_expr(path: pathlib.Path, fmt: str, index_col: Optional[str], transpose: bool) -> pd.DataFrame:
    if fmt == "auto":
        fmt = "parquet" if path.suffix.lower() in {".parquet", ".pq"} else "csv"
    if fmt == "parquet":
        df = pd.read_parquet(path)
    else:
        idx = None
        if index_col is not None:
            try:
                idx = int(index_col)
            except Exception:
                idx = index_col
        df = pd.read_csv(path, index_col=idx)
    if transpose:
        df = df.transpose()
    # At this point: rows=samples, cols=genes (symbols preferred)
    return df


def clean_symbols(df: pd.DataFrame) -> pd.DataFrame:
    # Uppercase columns and drop non gene-like tokens; deduplicate by mean
    cols = [str(c).upper().strip() for c in df.columns]
    df = df.copy()
    df.columns = cols
    # Remove suspicious tokens
    df = df.loc[:, [c for c in df.columns if c and c != "NA" and c != "NAN" and c != "NULL" and c != "#N/A"]]
    # Deduplicate gene symbols by mean
    df = df.groupby(level=0, axis=1).mean()
    return df


def _parse_gmt(path: pathlib.Path) -> dict[str, list[str]]:
    gs: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0]
                genes = [g.strip() for g in parts[2:] if g.strip()]
                gs[name] = genes
    return gs


def _load_hallmark_gene_sets(lib: str) -> dict[str, list[str]]:
    """Load Hallmark gene sets either from a local .gmt file or via gseapy with robust name candidates."""
    path = pathlib.Path(lib)
    if path.exists():
        return _parse_gmt(path)
    # Try fetching via gseapy
    try:
        import gseapy as gp
    except Exception as e:
        raise RuntimeError(f"gseapy not available and no local .gmt provided: {e}")
    candidates = [
        "MSigDB_Hallmark_2024",
        "MSigDB_Hallmark_2023",
        "MSigDB_Hallmark_2020",
        "Hallmark",
    ]
    last_err: Exception | None = None
    for name in candidates:
        try:
            gs = gp.get_library(name=name)
            if isinstance(gs, dict) and gs:
                return gs
        except Exception as e:  # keep trying
            last_err = e
            continue
    raise RuntimeError(f"Unable to fetch Hallmark gene sets via gseapy. Provide a local .gmt via --library. Last error: {last_err}")


def compute_pathways_ssgsea(df_expr: pd.DataFrame, library: str) -> pd.DataFrame:
    try:
        import gseapy as gp
    except Exception as e:
        raise RuntimeError(f"gseapy is required for ssGSEA: {e}")

    # Load gene sets
    gene_sets = _load_hallmark_gene_sets(library)
    # Normalize symbols to uppercase to match expression columns
    gene_sets = {k: [g.upper() for g in v] for k, v in gene_sets.items()}

    # gseapy expects gene rows, sample columns
    expr_for_gp = df_expr.transpose()
    # Ensure gene index unique
    if not expr_for_gp.index.is_unique:
        expr_for_gp = expr_for_gp.groupby(level=0).mean()

    res = gp.ssgsea(
        data=expr_for_gp,
        gene_sets=gene_sets,
        outdir=None,
        min_size=10,
        permutation_num=0,
        processes=1,
    )
    long = res.res2d
    if not {"Name", "Term"}.issubset(long.columns):
        raise RuntimeError("Unexpected gseapy ssgsea output format")
    pivot = long.pivot(index="Name", columns="Term", values=("NES" if "NES" in long.columns else "ES"))
    pivot.index.name = None
    # Normalize column names to HALLMARK_* format to match training
    def _norm(term: str) -> str:
        t = str(term).strip()
        if t.upper().startswith("HALLMARK_"):
            return t.upper()
        # remove punctuation that often appears in pretty terms
        for ch in ["-", " ", "/", ":", ",", "(" , ")"]:
            t = t.replace(ch, "_")
        t = "_".join([p for p in t.split("_") if p])
        return ("HALLMARK_" + t).upper()
    pivot.columns = [_norm(c) for c in pivot.columns]
    return pivot


def compute_pathways_meanz(df_expr: pd.DataFrame, library: str) -> pd.DataFrame:
    # mean-z scoring using Hallmark gene sets loaded locally or via gseapy
    try:
        gene_sets = _load_hallmark_gene_sets(library)
    except Exception as e:
        raise RuntimeError(f"Hallmark gene sets unavailable for meanz: {e}")
    # z-score genes across samples
    z = (df_expr - df_expr.mean()) / (df_expr.std(ddof=0).replace(0, 1.0))
    scores = {}
    for term, genes in gene_sets.items():
        genes_up = [g.upper() for g in genes]
        inter = [g for g in genes_up if g in z.columns]
        if len(inter) < 3:
            continue
        scores[term] = z[inter].mean(axis=1)
    if not scores:
        raise RuntimeError("No pathways passed min gene count for meanz; check gene naming or provide a valid Hallmark .gmt via --library.")
    df = pd.DataFrame(scores, index=df_expr.index)
    # Normalize columns to HALLMARK_* format
    def _norm(term: str) -> str:
        t = str(term).strip()
        if t.upper().startswith("HALLMARK_"):
            return t.upper()
        for ch in ["-", " ", "/", ":", ",", "(", ")"]:
            t = t.replace(ch, "_")
        t = "_".join([p for p in t.split("_") if p])
        return ("HALLMARK_" + t).upper()
    df.columns = [_norm(c) for c in df.columns]
    return df


def _alias(name: str) -> str:
    """Canonicalize pathway names across formats for matching.
    - Drop leading 'HALLMARK_'
    - Uppercase
    - Remove all non-alphanumeric characters
    """
    s = str(name).strip()
    if s.upper().startswith("HALLMARK_"):
        s = s.split("_", 1)[1]
    s = s.upper()
    # Remove non-alphanumerics
    s = "".join(ch for ch in s if ch.isalnum())
    # Handle common Hallmark naming quirks/synonyms
    # TNF-alpha vs TNFA
    s = s.replace("TNFALPHA", "TNFA")
    # Occasional typo 'Pperoxisome' in some exports
    if s.startswith("PPEROXISOME"):
        s = "PEROXISOME" + s[len("PPEROXISOME"):]
    return s


def align_features(X_ext: pd.DataFrame, model_dir: pathlib.Path) -> tuple[pd.DataFrame, dict]:
    coef_path = model_dir / "coefficients.csv"
    if not coef_path.exists():
        raise FileNotFoundError(f"Missing coefficients.csv in {model_dir}")
    coef_cols = list(pd.read_csv(coef_path, index_col=0).columns)

    # Build alias maps
    coef_alias_to_name = {_alias(c): c for c in coef_cols}
    ext_alias_to_name = {_alias(c): c for c in X_ext.columns}

    # Align using alias match; fill missing with zeros
    aligned_data = {}
    matched = []
    missing = []
    for coef_col in coef_cols:
        key = _alias(coef_col)
        if key in ext_alias_to_name:
            src = ext_alias_to_name[key]
            aligned_data[coef_col] = X_ext[src]
            matched.append((coef_col, src))
        else:
            aligned_data[coef_col] = pd.Series(0.0, index=X_ext.index)
            missing.append(coef_col)

    X_aligned = pd.DataFrame(aligned_data, index=X_ext.index)
    debug = {
        "alias_matched_count": len(matched),
        "alias_missing_count": len(missing),
        "alias_example_matches": matched[:10],
        "alias_example_missing": missing[:10],
    }
    return X_aligned, debug


def main():
    args = parse_args()
    expr_path = pathlib.Path(args.expr)
    model_dir = pathlib.Path(args.model_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_expr = load_expr(expr_path, args.expr_format, args.index_col, args.transpose)
    X_expr = clean_symbols(X_expr)

    if args.method == "ssgsea":
        try:
            X_pw = compute_pathways_ssgsea(X_expr, args.library)
        except Exception as e:
            print(f"[warn] ssGSEA failed ({e}); falling back to meanz with --library={args.library}.")
            X_pw = compute_pathways_meanz(X_expr, args.library)
    else:
        X_pw = compute_pathways_meanz(X_expr, args.library)

    # Ensure index formats and align to model features
    X_pw.index = X_pw.index.astype(str)
    # Save raw pathways before alignment for debugging if requested
    try:
        if args.save_pathways:
            X_pw.to_csv(out_dir / "pathways_matrix_raw.csv")
    except Exception:
        pass

    # Alignment diagnostics
    coef_path = model_dir / "coefficients.csv"
    coef_cols = list(pd.read_csv(coef_path, index_col=0).columns)
    had_cols = set(X_pw.columns)
    missing_direct = [c for c in coef_cols if c not in had_cols]
    extra_direct = [c for c in X_pw.columns if c not in set(coef_cols)]

    X_pw, alias_debug = align_features(X_pw, model_dir)
    # After alignment, compute simple sparsity/variance diagnostics
    nz_per_sample = (X_pw != 0).sum(axis=1)
    var_per_feature = X_pw.var(axis=0).to_dict()
    debug = {
        "n_samples": int(X_pw.shape[0]),
        "n_pathway_features_raw": int(len(had_cols)),
        "n_model_features": int(len(coef_cols)),
    "n_missing_filled_with_zero_direct": int(len(missing_direct)),
    "n_extra_dropped_direct": int(len(extra_direct)),
    "alias_matched_count": int(alias_debug.get("alias_matched_count", 0)),
    "alias_missing_count": int(alias_debug.get("alias_missing_count", 0)),
        "nonzero_features_per_sample_min": int(nz_per_sample.min()) if len(nz_per_sample) else 0,
        "nonzero_features_per_sample_median": float(nz_per_sample.median()) if len(nz_per_sample) else 0.0,
        "nonzero_features_per_sample_max": int(nz_per_sample.max()) if len(nz_per_sample) else 0,
        # include a small sample of feature variances for quick sanity check
        "sample_feature_variances": {k: float(v) for k, v in list(var_per_feature.items())[:10]},
    }
    try:
        (out_dir / "debug_alignment.json").write_text(json.dumps(debug, indent=2))
    except Exception:
        pass

    # Predict
    model = joblib.load(model_dir / "model.joblib")
    preds = model.predict(X_pw)
    proba = model.predict_proba(X_pw)
    final_est = getattr(model, "named_steps", {}).get("logisticregression", model)
    classes = list(getattr(final_est, "classes_", []))

    # Save predictions and probabilities
    pred_df = pd.DataFrame({
        "sample_id": X_pw.index,
        "subtype_pred": preds,
    })
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    proba_df = pd.DataFrame(proba, index=X_pw.index, columns=[f"proba_{c}" for c in classes])
    proba_df.to_csv(out_dir / "probabilities.csv")

    # Optional labels and metrics
    metrics = {}
    if args.labels_csv:
        y_df = pd.read_csv(args.labels_csv)
        if "sample_id" not in y_df.columns or args.label_column not in y_df.columns:
            raise ValueError("labels CSV must have columns: sample_id and the specified label column")
        y_df["sample_id"] = y_df["sample_id"].astype(str)
        merged = pred_df.merge(y_df[["sample_id", args.label_column]], on="sample_id", how="inner")
        if not merged.empty:
            from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
            y_true = merged[args.label_column].astype(str)
            y_hat = merged["subtype_pred"].astype(str)
            metrics["macro_f1"] = float(f1_score(y_true, y_hat, average="macro"))
            metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_hat))
            # Align proba
            proba_eval = proba_df.loc[merged["sample_id"].values]
            try:
                metrics["auroc_ovr"] = float(roc_auc_score(y_true, proba_eval.values, multi_class="ovr"))
            except Exception:
                pass
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Saved external evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()
