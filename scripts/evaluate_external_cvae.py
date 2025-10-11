"""Evaluate a trained CVAE classifier on an external expression dataset.

This mirrors scripts/evaluate_external.py but loads a CVAE checkpoint and
aligns features against the training Hallmark feature list (from the training
pathway matrix), with robust alias matching.

Outputs: predictions.csv, probabilities.csv, debug_alignment.json and optional
pathways_matrix_raw.csv when --save-pathways is set.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import torch

# Ensure project root is on sys.path so we can import from src/
import sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conditional_vae import ConditionalVAE, CVAEConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="External expression matrix (CSV or Parquet)")
    ap.add_argument("--expr-format", choices=["auto", "csv", "parquet"], default="auto")
    ap.add_argument("--transpose", action="store_true", help="Transpose after loading (genes in rows -> columns)")
    ap.add_argument("--index-col", type=str, default=None, help="CSV index column name or 0-based index; default None")
    ap.add_argument("--model-dir", required=True, help="CVAE run directory containing best.pt/cvae.pt and classes.json")
    ap.add_argument("--out-dir", required=True, help="Where to write predictions and metrics")
    ap.add_argument("--method", choices=["ssgsea", "meanz"], default="ssgsea")
    ap.add_argument("--library", default="hallmark", help="'hallmark' to fetch via gseapy or a path to local .gmt")
    ap.add_argument("--train-feature-ref", default="data/processed_pathways_ssgsea_true/X.parquet",
                    help="Pathway matrix from training to derive the feature list (parquet).")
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
    return df


def clean_symbols(df: pd.DataFrame) -> pd.DataFrame:
    cols = [str(c).upper().strip() for c in df.columns]
    df = df.copy()
    df.columns = cols
    df = df.loc[:, [c for c in df.columns if c and c not in {"NA", "NAN", "NULL", "#N/A"}]]
    # Deduplicate gene symbols by mean
    # axis parameter is deprecated; use transpose-groupby-transpose pattern
    df = df.T.groupby(level=0).mean().T
    return df


def _parse_gmt(path: pathlib.Path) -> Dict[str, List[str]]:
    gs: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0]
                genes = [g.strip() for g in parts[2:] if g.strip()]
                gs[name] = genes
    return gs


def _load_hallmark_gene_sets(lib: str) -> Dict[str, List[str]]:
    path = pathlib.Path(lib)
    if path.exists():
        return _parse_gmt(path)
    try:
        import gseapy as gp
    except Exception as e:
        raise RuntimeError(f"gseapy not available and no local .gmt provided: {e}")
    for name in ["MSigDB_Hallmark_2024", "MSigDB_Hallmark_2023", "MSigDB_Hallmark_2020", "Hallmark"]:
        try:
            gs = gp.get_library(name=name)
            if isinstance(gs, dict) and gs:
                return gs
        except Exception:
            continue
    raise RuntimeError("Unable to fetch Hallmark gene sets via gseapy. Provide a local .gmt via --library.")


def compute_pathways_ssgsea(df_expr: pd.DataFrame, library: str) -> pd.DataFrame:
    try:
        import gseapy as gp
    except Exception as e:
        raise RuntimeError(f"gseapy is required for ssGSEA: {e}")
    gene_sets = _load_hallmark_gene_sets(library)
    gene_sets = {k: [g.upper() for g in v] for k, v in gene_sets.items()}
    expr_for_gp = df_expr.transpose()
    if not expr_for_gp.index.is_unique:
        expr_for_gp = expr_for_gp.groupby(level=0).mean()
    res = gp.ssgsea(data=expr_for_gp, gene_sets=gene_sets, outdir=None, min_size=10, permutation_num=0, processes=1)
    long = res.res2d
    if not {"Name", "Term"}.issubset(long.columns):
        raise RuntimeError("Unexpected gseapy ssgsea output format")
    pivot = long.pivot(index="Name", columns="Term", values=("NES" if "NES" in long.columns else "ES"))
    pivot.index.name = None
    # Normalize to pretty Hallmark names (remove HALLMARK_ and pretty print)
    def _pretty(term: str) -> str:
        t = str(term).strip()
        if t.upper().startswith("HALLMARK_"):
            t = t.split("_", 1)[1]
        t = t.replace("_", " ")
        t = t.replace(" PI3K ", " PI3K/") if "PI3K" in t and "AKT" in t else t
        # standardize capitalization similar to training columns
        return " ".join(w.capitalize() if w.isalpha() else w for w in t.split())
    pivot.columns = [_pretty(c) for c in pivot.columns]
    return pivot


def compute_pathways_meanz(df_expr: pd.DataFrame, library: str) -> pd.DataFrame:
    gene_sets = _load_hallmark_gene_sets(library)
    z = (df_expr - df_expr.mean()) / (df_expr.std(ddof=0).replace(0, 1.0))
    scores = {}
    for term, genes in gene_sets.items():
        genes_up = [g.upper() for g in genes]
        inter = [g for g in genes_up if g in z.columns]
        if len(inter) < 3:
            continue
        scores[term] = z[inter].mean(axis=1)
    df = pd.DataFrame(scores, index=df_expr.index)
    # Normalize to pretty names
    def _pretty(term: str) -> str:
        t = str(term).strip()
        if t.upper().startswith("HALLMARK_"):
            t = t.split("_", 1)[1]
        t = t.replace("_", " ")
        return " ".join(w.capitalize() if w.isalpha() else w for w in t.split())
    df.columns = [_pretty(c) for c in df.columns]
    return df


def _alias(name: str) -> str:
    s = str(name).strip().upper()
    if s.startswith("HALLMARK_"):
        s = s.split("_", 1)[1]
    s = "".join(ch for ch in s if ch.isalnum())
    s = s.replace("TNFALPHA", "TNFA")
    if s.startswith("PPEROXISOME"):
        s = "PEROXISOME" + s[len("PPEROXISOME"):]
    return s


def get_training_feature_list(path_ref: pathlib.Path) -> List[str]:
    scores = pd.read_parquet(path_ref)
    # Heuristic: features are the 50 Hallmark names, either in columns or index
    if 40 <= scores.shape[1] <= 70:
        return list(scores.columns)
    if 40 <= scores.shape[0] <= 70:
        return list(scores.index)
    raise RuntimeError("Unable to infer training feature list from reference matrix; please provide a 50-pathway matrix.")


def align_to_features(X_ext: pd.DataFrame, feature_list: List[str]) -> tuple[pd.DataFrame, dict]:
    # Build alias maps
    feat_alias_to_name = {_alias(c): c for c in feature_list}
    ext_alias_to_name = {_alias(c): c for c in X_ext.columns}

    aligned = {}
    matched = []
    missing = []
    for f in feature_list:
        key = _alias(f)
        if key in ext_alias_to_name:
            src = ext_alias_to_name[key]
            aligned[f] = X_ext[src]
            matched.append((f, src))
        else:
            aligned[f] = pd.Series(0.0, index=X_ext.index)
            missing.append(f)
    X_aligned = pd.DataFrame(aligned, index=X_ext.index)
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

    # Compute pathways
    if args.method == "ssgsea":
        try:
            X_pw = compute_pathways_ssgsea(X_expr, args.library)
        except Exception as e:
            print(f"[warn] ssGSEA failed ({e}); falling back to meanz.")
            X_pw = compute_pathways_meanz(X_expr, args.library)
    else:
        X_pw = compute_pathways_meanz(X_expr, args.library)

    # Ensure numeric dtype
    try:
        X_pw = X_pw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    except Exception:
        pass

    # Save raw pathways before alignment if requested
    if args.save_pathways:
        try:
            X_pw.to_csv(out_dir / "pathways_matrix_raw.csv")
        except Exception:
            pass

    # Align to training feature list
    feature_list = get_training_feature_list(pathlib.Path(args.train_feature_ref))
    X_aligned, alias_debug = align_to_features(X_pw, feature_list)
    # Ensure aligned matrix is numeric
    try:
        X_aligned = X_aligned.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    except Exception:
        pass

    # Load CVAE
    classes = json.loads((model_dir / "classes.json").read_text())["classes"]
    # Determine checkpoint path
    ckpt = model_dir / "best.pt"
    if not ckpt.exists():
        ckpt = model_dir / "cvae.pt"
    # Infer latent_dim from metrics.json or checkpoint state dict to avoid size mismatch
    latent_dim = 32
    metrics_path = model_dir / "metrics.json"
    if metrics_path.exists():
        try:
            m = json.loads(metrics_path.read_text())
            if isinstance(m, dict) and "latent_dim" in m:
                latent_dim = int(m["latent_dim"])
        except Exception:
            pass
    try:
        sd = torch.load(ckpt, map_location="cpu")
        if isinstance(sd, dict):
            # state_dict may be nested or flat; look for mu.weight
            for key in ["mu.weight", "module.mu.weight"]:
                if key in sd and hasattr(sd[key], "shape"):
                    latent_dim = int(sd[key].shape[0])
                    break
    except Exception:
        # If loading state dict for inspection fails, we'll fall back to metrics/default
        sd = None

    cfg = CVAEConfig(input_dim=len(feature_list), n_classes=len(classes), latent_dim=latent_dim)
    model = ConditionalVAE(cfg)
    # Load weights
    if sd is None:
        sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X_aligned.values, dtype=torch.float32)
        recon, mu, logvar, z, logits = model(X_tensor)
        proba = torch.softmax(logits, dim=1).numpy()
    pred_idx = proba.argmax(axis=1)
    pred_labels = [classes[i] for i in pred_idx]

    # Save outputs
    pd.DataFrame({"sample_id": X_aligned.index, "subtype_pred": pred_labels}).to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(proba, index=X_aligned.index, columns=[f"proba_{c}" for c in classes]).to_csv(out_dir / "probabilities.csv")
    # Save embeddings and logits for downstream visualization
    try:
        import pyarrow  # noqa: F401
        pd.DataFrame(z.numpy(), index=X_aligned.index, columns=[f"z{i}" for i in range(z.shape[1])]).to_parquet(out_dir / "embeddings.parquet")
        pd.DataFrame(logits.numpy(), index=X_aligned.index, columns=[f"logit_{c}" for c in classes]).to_parquet(out_dir / "logits.parquet")
    except Exception:
        # Fallback to CSV if parquet engine missing
        pd.DataFrame(z.numpy(), index=X_aligned.index, columns=[f"z{i}" for i in range(z.shape[1])]).to_csv(out_dir / "embeddings.csv")
        pd.DataFrame(logits.numpy(), index=X_aligned.index, columns=[f"logit_{c}" for c in classes]).to_csv(out_dir / "logits.csv")

    # Debug
    nz_per_sample = (X_aligned != 0).sum(axis=1)
    var_per_feature = X_aligned.var(axis=0).to_dict()
    debug = {
        "n_samples": int(X_aligned.shape[0]),
        "n_features": int(X_aligned.shape[1]),
        **alias_debug,
        "nonzero_features_per_sample_min": int(nz_per_sample.min()) if len(nz_per_sample) else 0,
        "nonzero_features_per_sample_median": float(nz_per_sample.median()) if len(nz_per_sample) else 0.0,
        "nonzero_features_per_sample_max": int(nz_per_sample.max()) if len(nz_per_sample) else 0,
        "sample_feature_variances": {k: float(v) for k, v in list(var_per_feature.items())[:10]},
        "ckpt": str(ckpt),
    }
    (out_dir / "debug_alignment.json").write_text(json.dumps(debug, indent=2))
    print(f"Saved CVAE external evaluation to {out_dir}")


if __name__ == "__main__":
    main()
