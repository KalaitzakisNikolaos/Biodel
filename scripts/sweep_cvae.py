from __future__ import annotations
import argparse
import itertools
import json
import pathlib
import subprocess


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-scores", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--label-col", default="pam50_subtype")
    ap.add_argument("--out-root", default="outputs/cvae_sweeps")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--betas", nargs="*", type=float, default=[0.1, 0.2, 0.5])
    ap.add_argument("--cls-weights", nargs="*", type=float, default=[1.0, 2.0, 3.0])
    return ap.parse_args()


def main():
    args = parse_args()
    out_root = pathlib.Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    runs = []
    for beta, cw in itertools.product(args.betas, args.cls_weights):
        outdir = out_root / f"b{beta}_cw{cw}"
        cmd = [
            "python", "-m", "src.training.train_cvae",
            "--pathway-scores", args.pathway_scores,
            "--labels", args.labels,
            "--splits", args.splits,
            "--label-col", args.label_col,
            "--latent-dim", str(args.latent_dim),
            "--beta", str(beta),
            "--cls-weight", str(cw),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--use-val", "--early-stopping",
            "--monitor", "val_macro_f1",
            "--outdir", str(outdir),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        # Collect metrics
        metrics_path = outdir / "metrics.json"
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text())
            runs.append({"beta": beta, "cls_weight": cw, "macro_f1": m.get("macro_f1"), "auroc_ovr": m.get("auroc_ovr"), "path": str(outdir)})

    # Save sweep summary
    (out_root / "sweep_summary.json").write_text(json.dumps(runs, indent=2))
    print("Sweep complete. Summary saved to", out_root / "sweep_summary.json")


if __name__ == "__main__":
    main()
