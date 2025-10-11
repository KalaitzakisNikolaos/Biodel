from __future__ import annotations
import argparse
import json
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, log_loss, brier_score_loss


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True, help="Path to logits.parquet (index=samples, columns=logit_class)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--label-col", default="pam50_subtype")
    ap.add_argument("--outdir", required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    logits = pd.read_parquet(args.logits)
    y = pd.read_csv(args.labels, index_col=0)[args.label_col].astype(str)
    splits = pd.read_csv(args.splits, index_col=0)["split"].astype(str)

    common = logits.index.intersection(y.index).intersection(splits.index)
    logits = logits.loc[common]
    y = y.loc[common]
    splits = splits.loc[common]

    val_ids = splits.index[splits == "val"].tolist()
    test_ids = splits.index[splits == "test"].tolist()
    if len(val_ids) == 0:
        raise SystemExit("No validation split found for temperature scaling.")

    logits_val = logits.loc[val_ids].values
    y_val = y.loc[val_ids].values
    logits_test = logits.loc[test_ids].values
    y_test = y.loc[test_ids].values

    # Fit temperature by minimizing NLL on validation
    T = 1.0
    def nll_at_T(Tv):
        p = softmax(logits_val / Tv)
        # Build y_true indicators
        uniq = sorted(np.unique(y))
        class_to_idx = {c: i for i, c in enumerate(uniq)}
        y_idx = np.array([class_to_idx[c] for c in y_val])
        return log_loss(y_idx, p, labels=list(range(len(uniq))))

    # Simple line search over T
    Ts = np.linspace(0.5, 3.0, 26)
    losses = [nll_at_T(t) for t in Ts]
    T_best = Ts[int(np.argmin(losses))]

    # Evaluate on test with and without calibration
    uniq = sorted(np.unique(y))
    class_to_idx = {c: i for i, c in enumerate(uniq)}
    y_test_idx = np.array([class_to_idx[c] for c in y_test])
    p_test_base = softmax(logits_test)
    p_test_cal = softmax(logits_test / T_best)

    # Convert probas back to labels
    pred_base = [uniq[i] for i in np.argmax(p_test_base, axis=1)]
    pred_cal = [uniq[i] for i in np.argmax(p_test_cal, axis=1)]

    def brier_multi(y_idx, P):
        n, k = P.shape
        Y = np.eye(k)[y_idx]
        return float(((P - Y) ** 2).sum() / n)

    metrics = {
        "T_best": float(T_best),
        "base": {
            "macro_f1": float(f1_score(y_test, pred_base, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred_base)),
            "auroc_ovr": float(roc_auc_score(y_test_idx, p_test_base, multi_class="ovr")),
            "log_loss": float(log_loss(y_test_idx, p_test_base, labels=list(range(len(uniq))))),
            "brier": brier_multi(y_test_idx, p_test_base),
        },
        "calibrated": {
            "macro_f1": float(f1_score(y_test, pred_cal, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred_cal)),
            "auroc_ovr": float(roc_auc_score(y_test_idx, p_test_cal, multi_class="ovr")),
            "log_loss": float(log_loss(y_test_idx, p_test_cal, labels=list(range(len(uniq))))),
            "brier": brier_multi(y_test_idx, p_test_cal),
        }
    }

    (outdir / "calibration_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Calibration complete. Metrics saved to", outdir / "calibration_metrics.json")


if __name__ == "__main__":
    main()
