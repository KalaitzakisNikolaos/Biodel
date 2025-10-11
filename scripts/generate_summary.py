from __future__ import annotations
import argparse
import json
import pathlib


def read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en-dir", default="outputs/elastic_net_pathways_ssgsea_en_broad")
    ap.add_argument("--cvae-sweep", default="outputs/cvae_sweeps/sweep_summary.json")
    ap.add_argument("--out", default="reports/summary.md")
    args = ap.parse_args()

    en_dir = pathlib.Path(args.en_dir)
    sweep_path = pathlib.Path(args.cvae_sweep)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load Elastic Net metrics
    en_metrics = read_json(en_dir / "metrics.json") or {}
    en_macro_f1 = en_metrics.get("test_metrics", {}).get("macro_f1") or en_metrics.get("macro_f1")
    en_auroc = en_metrics.get("test_metrics", {}).get("auroc_ovr") or en_metrics.get("auroc_ovr")
    en_bal_acc = en_metrics.get("test_metrics", {}).get("balanced_accuracy") or en_metrics.get("balanced_accuracy")

    # Load CVAE sweep and pick best by macro_f1
    sweep = read_json(sweep_path) or []
    best = None
    for run in sweep:
        if best is None or (run.get("macro_f1") or -1) > (best.get("macro_f1") or -1):
            best = run
    cvae_macro_f1 = best.get("macro_f1") if best else None
    cvae_auroc = best.get("auroc_ovr") if best else None
    cvae_path = pathlib.Path(best.get("path")) if best else None
    # Optional: load balanced accuracy from that run's metrics.json
    cvae_bal_acc = None
    if cvae_path and (pathlib.Path(cvae_path) / "metrics.json").exists():
        cmet = read_json(pathlib.Path(cvae_path) / "metrics.json") or {}
        cvae_bal_acc = cmet.get("balanced_accuracy") or cmet.get("test_metrics", {}).get("balanced_accuracy")

    # Optional calibration
    calib_metrics = None
    if cvae_path and (pathlib.Path(cvae_path) / "calibration" / "calibration_metrics.json").exists():
        calib_metrics = read_json(pathlib.Path(cvae_path) / "calibration" / "calibration_metrics.json")

    md = []
    md.append("# BRCA PAM50: Elastic Net vs Conditional VAE\n")
    md.append("This summary compares our Elastic Net baseline using Hallmark ssGSEA pathways with the best Conditional VAE (CVAE) trained and selected via validation.\n")
    md.append("\n## Models\n")
    md.append(f"- Elastic Net: `{en_dir.as_posix()}`\n")
    if cvae_path:
        md.append(f"- Best CVAE: `{cvae_path.as_posix()}`\n")
    md.append("\n## Test metrics\n")
    md.append("- Elastic Net (ssGSEA):\n")
    md.append(f"  - macro F1: {en_macro_f1:.3f}\n" if en_macro_f1 is not None else "  - macro F1: n/a\n")
    md.append(f"  - AUROC (OvR): {en_auroc:.3f}\n" if en_auroc is not None else "  - AUROC (OvR): n/a\n")
    md.append(f"  - Balanced accuracy: {en_bal_acc:.3f}\n" if en_bal_acc is not None else "  - Balanced accuracy: n/a\n")
    md.append("- Best CVAE:\n")
    md.append(f"  - macro F1: {cvae_macro_f1:.3f}\n" if cvae_macro_f1 is not None else "  - macro F1: n/a\n")
    md.append(f"  - AUROC (OvR): {cvae_auroc:.3f}\n" if cvae_auroc is not None else "  - AUROC (OvR): n/a\n")
    md.append(f"  - Balanced accuracy: {cvae_bal_acc:.3f}\n" if cvae_bal_acc is not None else "  - Balanced accuracy: n/a\n")

    if calib_metrics:
        md.append("\n## Calibration (CVAE)\n")
        T_best = calib_metrics.get("T_best")
        base = calib_metrics.get("base", {})
        cal = calib_metrics.get("calibrated", {})
        md.append(f"- T_best = {T_best}\n")
        md.append(f"- log-loss: {base.get('log_loss'):.3f} → {cal.get('log_loss'):.3f}\n")
        md.append(f"- Brier: {base.get('brier'):.3f} → {cal.get('brier'):.3f}\n")
        md.append(f"- AUROC: {base.get('auroc_ovr'):.3f} → {cal.get('auroc_ovr'):.3f}\n")

    md.append("\n## Artifacts\n")
    md.append(f"- Data: `data/processed_pathways_ssgsea_true/`\n")
    md.append(f"- Elastic Net: `{en_dir.as_posix()}`\n")
    if cvae_path:
        md.append(f"- CVAE: `{cvae_path.as_posix()}`\n")
        md.append(f"- CVAE calibration: `{(cvae_path / 'calibration').as_posix()}`\n")

    out_path.write_text("\n".join(md), encoding="utf-8")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
