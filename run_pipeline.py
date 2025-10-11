"""High-level pipeline orchestrator skeleton.

Reads config.yaml and sequentially performs steps (placeholders):
1. Preprocess expression (if not existing)
2. Compute pathway scores
3. Train Elastic Net
4. Train / evaluate VAE extension (optional flag)
"""
from __future__ import annotations
import argparse
import subprocess
import yaml
import pathlib


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--run-vae", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))

    # This is a skeleton; adapt commands once data paths are concrete
    # Example placeholders (user should replace counts/metadata paths)
    preprocess_cmd = [
        "python", "src/data/preprocess_expression.py",
        "--counts", "data/raw/tcga_counts.tsv",
        "--metadata", "data/raw/tcga_metadata.csv",
        "--tpm", "--log2"
    ]
    print("[STEP] Preprocess expression:", " ".join(preprocess_cmd))
    # subprocess.run(preprocess_cmd, check=True)

    gsva_cmd = [
        "python", "src/features/compute_gsva.py",
        "--expression", "data/processed/X_train.parquet",
        "--output", "data/processed/pathway_scores.parquet"
    ]
    print("[STEP] Compute pathway scores:", " ".join(gsva_cmd))
    # subprocess.run(gsva_cmd, check=True)

    train_cmd = [
        "python", "src/training/train_classifier.py",
        "--train", "data/processed/pathway_scores.parquet",
        "--y-train", "data/processed/y_train.csv"
    ]
    print("[STEP] Train classifier:", " ".join(train_cmd))
    # subprocess.run(train_cmd, check=True)

    if args.run_vae:
        vae_cmd = [
            "python", "src/training/train_vae.py",
            "--pathway-scores", "data/processed/pathway_scores.parquet",
            "--labels", "data/processed/y_train.csv"
        ]
        print("[STEP] Train VAE:", " ".join(vae_cmd))
        # subprocess.run(vae_cmd, check=True)

    print("Pipeline skeleton completed (commands were printed, not executed).")


if __name__ == "__main__":
    main()
