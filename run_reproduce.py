from __future__ import annotations
import argparse
import subprocess
import pathlib


def run(cmd: list[str]):
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true", help="Only regenerate reports/summary.md")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = pathlib.Path(args.root)

    if not args.summary_only:
        # Elastic Net (assumes processed pathways available)
        run([
            "python", "scripts/train_elastic_net.py",
            "--in-dir", "data/processed_pathways_ssgsea_true",
            "--out-dir", "outputs/elastic_net_pathways_ssgsea_en_broad",
            "--mode", "elasticnet",
            "--grid_C", "0.05", "0.1", "0.25", "0.5", "1.0", "2.0",
            "--grid_l1", "0.05", "0.1", "0.2", "0.3", "0.5", "0.7",
            "--n_jobs", "1", "--max_iter", "5000", "--selection_split", "val", "--class_weight", "balanced",
        ])

        # CVAE sweep (small)
        run([
            "python", "scripts/sweep_cvae.py",
            "--pathway-scores", "data/processed_pathways_ssgsea_true/X.parquet",
            "--labels", "data/processed_pathways_ssgsea_true/y.csv",
            "--splits", "data/processed_pathways_ssgsea_true/splits.csv",
            "--label-col", "pam50_subtype",
            "--out-root", "outputs/cvae_sweeps",
            "--latent-dim", "16", "--epochs", "80", "--batch-size", "64", "--lr", "0.001",
            "--betas", "0.1", "0.2", "0.5", "--cls-weights", "1.0", "2.0", "3.0",
        ])

        # Calibrate best (example uses b0.2_cw3.0 by default; adjust if needed)
        run([
            "python", "scripts/calibrate_cvae.py",
            "--logits", "outputs/cvae_sweeps/b0.2_cw3.0/logits.parquet",
            "--labels", "data/processed_pathways_ssgsea_true/y.csv",
            "--splits", "data/processed_pathways_ssgsea_true/splits.csv",
            "--label-col", "pam50_subtype",
            "--outdir", "outputs/cvae_sweeps/b0.2_cw3.0/calibration",
        ])

        # Plot UMAP
        run([
            "python", "scripts/plot_vae_embeddings.py",
            "--embeddings", "outputs/cvae_sweeps/b0.2_cw3.0/embeddings.parquet",
            "--labels", "data/processed_pathways_ssgsea_true/y.csv",
            "--label-col", "pam50_subtype",
            "--outdir", "reports/vae_embeddings_cvae_best",
        ])

    # Summary generation (always)
    run([
        "python", "scripts/generate_summary.py",
        "--en-dir", "outputs/elastic_net_pathways_ssgsea_en_broad",
        "--cvae-sweep", "outputs/cvae_sweeps/sweep_summary.json",
        "--out", "reports/summary.md",
    ])

    print("All done.")


if __name__ == "__main__":
    main()
