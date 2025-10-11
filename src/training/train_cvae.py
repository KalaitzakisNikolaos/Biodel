"""Train Conditional VAE with a classifier head.

Uses processed pathway scores, labels, and splits. Trains on train+val and evaluates on test.
Saves model, history, embeddings, logits, and metrics.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, classification_report, confusion_matrix
from ..models.conditional_vae import ConditionalVAE, CVAEConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-scores", required=True, help="Parquet of pathway matrix (samples x pathways or pathways x samples)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--label-col", default="pam50_subtype")
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--cls-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--outdir", default="outputs/cvae")
    # Validation / early stopping
    ap.add_argument("--use-val", action="store_true", help="Use 'train' only for training and 'val' for validation")
    ap.add_argument("--early-stopping", action="store_true")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--monitor", choices=["val_ce", "val_macro_f1"], default="val_macro_f1")
    return ap.parse_args()


def align_matrix(scores: pd.DataFrame, y: pd.Series, splits: pd.Series):
    overlap_cols = len(scores.columns.intersection(y.index))
    overlap_idx = len(scores.index.intersection(y.index))
    if overlap_cols == 0 and overlap_idx == 0:
        raise ValueError("No alignment between scores and labels (index/columns)")
    if overlap_cols >= overlap_idx:
        samples = scores.columns.intersection(y.index).intersection(splits.index)
        X_df = scores[samples].T
    else:
        samples = scores.index.intersection(y.index).intersection(splits.index)
        X_df = scores.loc[samples]
    y = y.loc[X_df.index]
    splits = splits.loc[X_df.index]
    return X_df, y, splits


def main():
    args = parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_parquet(args.pathway_scores)
    y = pd.read_csv(args.labels, index_col=0)[args.label_col].astype(str)
    splits = pd.read_csv(args.splits, index_col=0)["split"].astype(str)

    X_df, y, splits = align_matrix(scores, y, splits)
    classes = sorted(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = y.map(class_to_idx)

    # Split
    if args.use_val:
        train_ids = splits.index[splits == "train"].tolist()
        val_ids = splits.index[splits == "val"].tolist()
    else:
        train_ids = splits.index[splits.isin(["train", "val"])].tolist()
        val_ids = []
    test_ids = splits.index[splits == "test"].tolist()

    X_train = torch.tensor(X_df.loc[train_ids].values, dtype=torch.float32)
    y_train = torch.tensor(y_idx.loc[train_ids].values, dtype=torch.long)
    X_test = torch.tensor(X_df.loc[test_ids].values, dtype=torch.float32)
    y_test = torch.tensor(y_idx.loc[test_ids].values, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)
    if args.use_val:
        X_val = torch.tensor(X_df.loc[val_ids].values, dtype=torch.float32)
        y_val = torch.tensor(y_idx.loc[val_ids].values, dtype=torch.long)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

    cfg = CVAEConfig(
        input_dim=X_df.shape[1], n_classes=len(classes), latent_dim=args.latent_dim,
        beta=args.beta, cls_weight=args.cls_weight
    )
    model = ConditionalVAE(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    history = []
    best_val_score = None
    best_epoch = 0
    epochs_no_improve = 0
    def compute_val_metrics():
        if not args.use_val:
            return None
        model.eval()
        with torch.no_grad():
            all_logits = []
            all_y = []
            for xb, yb in val_loader:
                recon, mu, logvar, z, logits = model(xb)
                all_logits.append(logits)
                all_y.append(yb)
            logits_cat = torch.cat(all_logits, dim=0)
            y_cat = torch.cat(all_y, dim=0)
            ce = torch.nn.functional.cross_entropy(logits_cat, y_cat).item()
            pred = logits_cat.argmax(dim=1)
            correct = (pred == y_cat).float().mean().item()
            # macro f1
            y_np = y_cat.numpy()
            pred_np = pred.numpy()
            from sklearn.metrics import f1_score
            macro_f1 = float(f1_score(y_np, pred_np, average="macro"))
        return {"val_ce": ce, "val_acc": correct, "val_macro_f1": macro_f1}
    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            recon, mu, logvar, z, logits = model(xb)
            loss_dict = model.loss_function(recon, xb, mu, logvar, logits, yb)
            loss_dict["loss"].backward()
            optimizer.step()
            batch_losses.append({k: v.item() for k, v in loss_dict.items()})
        avg = {k: float(np.mean([d[k] for d in batch_losses])) for k in batch_losses[0].keys()}
        val_metrics = compute_val_metrics()
        if val_metrics:
            avg.update(val_metrics)
            # Early stopping logic
            monitor_val = val_metrics[args.monitor]
            if best_val_score is None:
                best_val_score = monitor_val
                best_epoch = epoch
                torch.save(model.state_dict(), outdir / "best.pt")
                epochs_no_improve = 0
            else:
                # Improvement direction depends on monitor metric
                improved = (
                    (monitor_val > best_val_score + args.min_delta)
                    if args.monitor == "val_macro_f1"
                    else (monitor_val < best_val_score - args.min_delta)
                )
                if improved:
                    best_val_score = monitor_val
                    best_epoch = epoch
                    torch.save(model.state_dict(), outdir / "best.pt")
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if args.early_stopping and epochs_no_improve >= args.patience:
                        print(f"Early stopping at epoch {epoch} (best {args.monitor}={best_val_score:.4f} at epoch {best_epoch})")
                        break

        history.append({"epoch": epoch, **avg})
        if epoch % 10 == 0:
            msg = f"Epoch {epoch}: loss={avg['loss']:.4f} recon={avg['recon']:.4f} kld={avg['kld']:.4f} ce={avg['ce']:.4f}"
            if val_metrics:
                msg += f" | val_ce={val_metrics['val_ce']:.4f} val_f1={val_metrics['val_macro_f1']:.4f}"
            print(msg)

    # Save model + history
    torch.save(model.state_dict(), outdir / "cvae.pt")
    (outdir / "training_history.json").write_text(json.dumps(history, indent=2))

    # If we used validation and saved a best checkpoint, load it for final inference
    if args.use_val and (outdir / "best.pt").exists():
        model.load_state_dict(torch.load(outdir / "best.pt"))

    # Inference on all samples to save embeddings and logits
    model.eval()
    with torch.no_grad():
        X_all = torch.tensor(X_df.values, dtype=torch.float32)
        recon, mu, logvar, z, logits = model(X_all)
    z_np = z.numpy()
    logits_np = logits.numpy()
    pd.DataFrame(z_np, index=X_df.index, columns=[f"z{i}" for i in range(z_np.shape[1])]).to_parquet(outdir / "embeddings.parquet")
    pd.DataFrame(logits_np, index=X_df.index, columns=[f"logit_{c}" for c in classes]).to_parquet(outdir / "logits.parquet")
    (outdir / "classes.json").write_text(json.dumps({"classes": classes}, indent=2))
    # Save best val metrics if available
    if args.use_val:
        best_val = compute_val_metrics()
        (outdir / "val_metrics.json").write_text(json.dumps(best_val, indent=2))

    # Evaluate on test
    y_test_np = y.loc[test_ids].values
    logits_test = logits_np[[X_df.index.get_loc(i) for i in test_ids]]
    pred_idx = logits_test.argmax(axis=1)
    pred_labels = [classes[i] for i in pred_idx]
    metrics = {
        "macro_f1": float(f1_score(y_test_np, pred_labels, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_test_np, pred_labels)),
        "report": classification_report(y_test_np, pred_labels, output_dict=True),
        "n_train": int(len(train_ids)),
        "n_test": int(len(test_ids)),
        "latent_dim": int(z_np.shape[1]),
    }
    # AUROC OvR from softmax
    try:
        proba_test = torch.softmax(torch.tensor(logits_test), dim=1).numpy()
        metrics["auroc_ovr"] = float(roc_auc_score(y_test_np, proba_test, multi_class="ovr"))
    except Exception as e:
        metrics["auroc_ovr_error"] = f"{type(e).__name__}: {e}"

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # Confusion matrix
    labels_sorted = sorted(set(y_test_np))
    cm = confusion_matrix(y_test_np, pred_labels, labels=labels_sorted)
    pd.DataFrame(cm, index=[f"true_{l}" for l in labels_sorted], columns=[f"pred_{l}" for l in labels_sorted]).to_csv(outdir / "confusion_matrix.csv")

    print(f"Saved CVAE metrics and artifacts to {outdir}")


if __name__ == "__main__":
    main()
