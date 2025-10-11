"""Train Elastic Net baseline on processed data.

Loads X (parquet or CSV), y, and splits; runs a small grid over C and l1_ratio,
trains on train+val, evaluates on test, and saves metrics and artifacts.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/processed", help="Directory with X.parquet (or X.csv), y.csv, splits.csv")
    ap.add_argument("--out-dir", default="outputs/elastic_net", help="Where to save model and metrics")
    ap.add_argument("--max_iter", type=int, default=2000)
    ap.add_argument("--grid_C", nargs="*", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--grid_l1", nargs="*", type=float, default=[0.3, 0.5])
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--mode", choices=["elasticnet", "quick"], default="elasticnet", help="quick = L2 only (faster)")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--selection_split", choices=["train", "val"], default="train", help="Use 'val' to select hyperparameters on validation split, then refit on train+val")
    ap.add_argument("--class_weight", choices=["balanced", "none"], default="none", help="Class weighting for LogisticRegression")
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


def main():
    args = parse_args()
    in_dir = pathlib.Path(args.in_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_X(in_dir)
    y = pd.read_csv(in_dir / "y.csv", index_col=0)["pam50_subtype"].astype(str)
    splits = pd.read_csv(in_dir / "splits.csv", index_col=0)["split"].astype(str)

    # Derive train/val/test ids from splits and intersect with X and y indices
    train_only_ids = splits[splits == "train"].index
    val_ids = splits[splits == "val"].index
    test_ids = splits[splits == "test"].index
    # Ensure intersection across all sets
    train_only_ids = [i for i in train_only_ids if i in y.index and i in X.index]
    val_ids = [i for i in val_ids if i in y.index and i in X.index]
    test_ids = [i for i in test_ids if i in y.index and i in X.index]

    # Fit/eval partitions
    if args.selection_split == "val" and len(val_ids) > 0:
        X_fit_sel = X.loc[train_only_ids]
        y_fit_sel = y.loc[train_only_ids]
        X_eval_sel = X.loc[val_ids]
        y_eval_sel = y.loc[val_ids]
        # Final refit will be on train+val
        train_refit_ids = [*train_only_ids, *val_ids]
    else:
        # Backward compatible: use train+val for fitting and selection metric on the same
        train_refit_ids = [*train_only_ids, *val_ids]
        X_fit_sel = X.loc[train_refit_ids]
        y_fit_sel = y.loc[train_refit_ids]
        X_eval_sel = X_fit_sel
        y_eval_sel = y_fit_sel

    X_refit = X.loc[train_refit_ids]
    y_refit = y.loc[train_refit_ids]
    X_test = X.loc[test_ids]
    y_test = y.loc[test_ids]

    # Simple grid search (no CV here because we already used val for model selection upstream)
    best_score = -np.inf
    best_model = None
    best_params = None
    errors: list[str] = []
    cw = None if args.class_weight == "none" else "balanced"

    if args.mode == "elasticnet":
        for C in args.grid_C:
            for l1 in args.grid_l1:
                try:
                    print(f"[grid] elasticnet C={C} l1={l1}")
                    model = make_pipeline(
                        StandardScaler(with_mean=True, with_std=True),
                        LogisticRegression(
                            penalty="elasticnet",
                            solver="saga",
                            multi_class="multinomial",
                            l1_ratio=l1,
                            C=C,
                            max_iter=args.max_iter,
                            n_jobs=args.n_jobs,
                            random_state=args.random_state,
                            tol=1e-3,
                            class_weight=cw,
                        ),
                    )
                    model.fit(X_fit_sel, y_fit_sel)
                    pred = model.predict(X_eval_sel)
                    f1 = f1_score(y_eval_sel, pred, average="macro")
                except Exception as e:
                    errors.append(f"C={C}, l1={l1}: {type(e).__name__}: {e}")
                    continue
                if f1 > best_score:
                    best_score = f1
                    best_model = model
                    best_params = {"solver": "saga", "penalty": "elasticnet", "C": C, "l1_ratio": l1}
    # Fallback to L2 or quick mode
    if best_model is None or args.mode == "quick":
        for C in args.grid_C:
            try:
                print(f"[grid] l2 C={C}")
                model = make_pipeline(
                    StandardScaler(with_mean=True, with_std=True),
                    LogisticRegression(
                        penalty="l2",
                        solver="lbfgs",
                        multi_class="multinomial",
                        C=C,
                        max_iter=args.max_iter,
                        n_jobs=args.n_jobs,
                        random_state=args.random_state,
                        tol=1e-3,
                        class_weight=cw,
                    ),
                )
                model.fit(X_fit_sel, y_fit_sel)
                pred = model.predict(X_eval_sel)
                f1 = f1_score(y_eval_sel, pred, average="macro")
            except Exception as e:
                errors.append(f"fallback C={C}: {type(e).__name__}: {e}")
                continue
            if f1 > best_score:
                best_score = f1
                best_model = model
        best_params = {"solver": "lbfgs", "penalty": "l2", "C": C}
    if best_model is None:
        raise RuntimeError("No model trained successfully. Errors: " + " | ".join(errors))

    # Refit best on train_refit (train+val if selection on val)
    # Extract estimator config from best_model
    final_est = getattr(best_model, "named_steps", {}).get("logisticregression", None)
    use_elastic = getattr(final_est, "penalty", None) == "elasticnet"
    if use_elastic:
        C = getattr(final_est, "C", None) or best_params.get("C")
        l1_ratio = getattr(final_est, "l1_ratio", None) or best_params.get("l1_ratio")
        refit_model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                multi_class="multinomial",
                l1_ratio=l1_ratio,
                C=C,
                max_iter=args.max_iter,
                n_jobs=args.n_jobs,
                random_state=args.random_state,
                tol=1e-3,
                class_weight=cw,
            ),
        )
    else:
        C = getattr(final_est, "C", None) or best_params.get("C")
        refit_model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                multi_class="multinomial",
                C=C,
                max_iter=args.max_iter,
                n_jobs=args.n_jobs,
                random_state=args.random_state,
                tol=1e-3,
                class_weight=cw,
            ),
        )
    refit_model.fit(X_refit, y_refit)

    # Evaluate on test
    y_pred = refit_model.predict(X_test)
    test_metrics = {
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
    }
    # AUROC (OvR) if possible
    try:
        proba = refit_model.predict_proba(X_test)
        test_metrics["auroc_ovr"] = float(roc_auc_score(y_test, proba, multi_class="ovr"))
    except Exception as e:
        test_metrics["auroc_ovr_error"] = f"{type(e).__name__}: {e}"

    # Confusion matrix
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    cm_path = out_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    # Classification report (test)
    cls_report = classification_report(y_test, y_pred, output_dict=True)

    # Non-zero coefficient stats
    nonzero = None
    # Prepare final estimator reference for downstream stats and exports
    final_est = getattr(refit_model, "named_steps", {}).get("logisticregression", refit_model)
    try:
        coefs = getattr(final_est, "coef_")
        nz_per_class = (np.abs(coefs) > 0).sum(axis=1).tolist()
        nz_union = int(((np.abs(coefs) > 0).any(axis=0)).sum())
        nonzero = {"per_class": nz_per_class, "union": nz_union}
    except Exception:
        pass

    # Save metrics and params
    (out_dir / "metrics.json").write_text(json.dumps({
        "best_params": best_params,
        "selection_split": args.selection_split,
        "class_weight": (None if args.class_weight == "none" else args.class_weight),
        "selection_macro_f1": float(best_score),
        "test_metrics": test_metrics,
        "classification_report": cls_report,
        "nonzero_features": nonzero,
        "n_train": int(X_refit.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_genes": int(X_refit.shape[1]),
    }, indent=2))

    # Persist model coefficients
    coef_path = out_dir / "coefficients.csv"
    # Extract coefficients even if wrapped in pipeline
    coef = getattr(final_est, "coef_", None)
    if coef is not None:
        coef_df = pd.DataFrame(coef, columns=X_refit.columns)
        coef_df.index = [f"class_{i}" for i in range(coef_df.shape[0])]
        coef_df.to_csv(coef_path)
        # Save top genes per class (by absolute weight)
        topk = 20
        tops = []
        class_labels = list(getattr(final_est, "classes_", np.arange(coef_df.shape[0])))
        for i, row in coef_df.iterrows():
            cls = class_labels[int(i.split("_")[-1])] if isinstance(class_labels[0], (str, int)) else i
            s = row.abs().sort_values(ascending=False).head(topk)
            for rank, (gene, val) in enumerate(s.items(), start=1):
                tops.append({"class": cls, "gene": gene, "abs_weight": float(val), "rank": rank})
        pd.DataFrame(tops).to_csv(out_dir / "top_genes_per_class.csv", index=False)
    else:
        # Write placeholder if unavailable
        pd.DataFrame({"note": ["coefficients not available"]}).to_csv(coef_path, index=False)

    # Save predictions and probabilities
    pred_df = pd.DataFrame({
        "sample_id": X_test.index,
        "subtype_true": y_test.values,
        "subtype_pred": y_pred,
    })
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    try:
        proba = refit_model.predict_proba(X_test)
        class_labels = list(getattr(final_est, "classes_", [])) or sorted(y.unique())
        proba_cols = [f"proba_{c}" for c in class_labels]
        proba_df = pd.DataFrame(proba, index=X_test.index, columns=proba_cols)
        proba_df.to_csv(out_dir / "test_probabilities.csv")
    except Exception:
        pass

    # Persist full pipeline
    joblib.dump(refit_model, out_dir / "model.joblib")

    print(f"Saved metrics.json, confusion_matrix.csv, coefficients.csv to {out_dir}")


if __name__ == "__main__":
    main()
