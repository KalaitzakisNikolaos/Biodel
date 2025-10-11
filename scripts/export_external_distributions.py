from __future__ import annotations
import argparse
import pathlib
import pandas as pd


PAM50_ORDER = [
    "Basal-like",
    "HER2-enriched",
    "Luminal A",
    "Luminal B",
    "Normal-like",
]


def load_counts(csv_path: pathlib.Path, label_col: str = "subtype_pred") -> pd.Series:
    df = pd.read_csv(csv_path)
    s = df[label_col].value_counts()
    s.name = csv_path.parent.name
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True, help="List of evaluator output folders to collate")
    ap.add_argument("--out-csv", required=True, help="Path to write distributions CSV")
    args = ap.parse_args()

    rows = []
    all_labels = set()
    series_list = []
    for out_dir in args.outputs:
        pred_csv = pathlib.Path(out_dir) / "predictions.csv"
        if not pred_csv.exists():
            continue
        s = load_counts(pred_csv)
        all_labels.update(s.index.tolist())
        s.name = pathlib.Path(out_dir).name
        series_list.append(s)

    if not series_list:
        raise SystemExit("No predictions.csv found in provided outputs")

    # Determine final column order: PAM50 order first where present, then any extras sorted
    labels = list(all_labels)
    ordered = [l for l in PAM50_ORDER if l in labels]
    extras = sorted([l for l in labels if l not in PAM50_ORDER])
    final_cols = ordered + extras

    for s in series_list:
        rows.append(s.reindex(final_cols, fill_value=0))

    df = pd.DataFrame(rows)
    out_path = pathlib.Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    print(f"Wrote distributions to {out_path}")


if __name__ == "__main__":
    main()
