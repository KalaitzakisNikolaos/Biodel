"""Calibrate model probabilities using validation split and evaluate on test.

Inputs:
- --in-dir: processed features dir with X, y, splits
- --model-dir: directory with trained model.joblib (fitted on train+val)
- --out-dir: where to save calibrated probabilities, metrics, and plots
- --method: sigmoid|isotonic|both

Flow:
1) Load X/y/splits. Use validation indices for calibration, test for evaluation.
2) Load trained pipeline (scaler + LR). Predict probabilities for val/test.
3) Fit CalibratedClassifierCV on validation (cv='prefit'), then evaluate on test.
4) Save calibrated probabilities and small metrics JSON.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Feature dir with X/y/splits")
    ap.add_argument("--model-dir", required=True, help="Directory with model.joblib from training")
    ap.add_argument("--out-dir", required=True, help="Directory to save calibrated outputs")
    ap.add_argument("--method", choices=["sigmoid", "isotonic", "both"], default="both")
    return ap.parse_args()


def load_X(in_dir: pathlib.Path) -> pd.DataFrame:
    p_parquet = in_dir / "X.parquet"
    p_csv = in_dir / "X.csv"
    if p_parquet.exists():
        return pd.read_parquet(p_parquet)
    elif p_csv.exists():
        return pd.read_csv(p_csv, index_col=0)
    else:
        raise FileNotFoundError(f"Neither {p_parquet} nor {p_csv} found.")


def evaluate(y_true: pd.Series, proba: np.ndarray, classes: list[str]) -> Dict[str, float]:
    try:
        auroc = float(roc_auc_score(y_true, proba, multi_class="ovr"))
    except Exception as e:
        auroc = None
    # Brier (mean over classes via one-vs-rest)
    y_onehot = pd.get_dummies(y_true, columns=classes)[classes].values
    brier = float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))
    ll = None
    try:
        ll = float(log_loss(y_true, proba, labels=classes))
    except Exception:
        pass
    return {"auroc_ovr": auroc, "brier_ovr": brier, "log_loss": ll}


def main():
    args = parse_args()
    in_dir = pathlib.Path(args.in_dir)
    model_dir = pathlib.Path(args.model_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    val_ids = splits[splits == "val"].index
    test_ids = splits[splits == "test"].index
    val_ids = [i for i in val_ids if i in X.index and i in y.index]
    test_ids = [i for i in test_ids if i in X.index and i in y.index]

    X_val, y_val = X.loc[val_ids], y.loc[val_ids]
    X_test, y_test = X.loc[test_ids], y.loc[test_ids]

    model = joblib.load(model_dir / "model.joblib")
    # Classes
    final_est = getattr(model, "named_steps", {}).get("logisticregression", model)
    classes = list(getattr(final_est, "classes_", [])) or sorted(y.unique())

    # Base probabilities
    proba_val = model.predict_proba(X_val)
    proba_test = model.predict_proba(X_test)
    base_metrics = evaluate(y_test, proba_test, classes)
    (out_dir / "base_metrics.json").write_text(json.dumps(base_metrics, indent=2))

    methods = (["sigmoid", "isotonic"] if args.method == "both" else [args.method])
    for m in methods:
        calib = CalibratedClassifierCV(model, method=m, cv="prefit")
        calib.fit(X_val, y_val)
        proba_cal = calib.predict_proba(X_test)

        # Save probabilities and metrics
        proba_cols = [f"proba_{c}" for c in classes]
        pd.DataFrame(proba_cal, index=X_test.index, columns=proba_cols).to_csv(out_dir / f"test_probabilities_{m}.csv")
        metrics = evaluate(y_test, proba_cal, classes)
        (out_dir / f"metrics_{m}.json").write_text(json.dumps(metrics, indent=2))

    print(f"Saved calibration outputs to {out_dir}")


if __name__ == "__main__":
    main()
