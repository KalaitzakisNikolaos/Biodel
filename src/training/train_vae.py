"""Train Pathway-VAE on pathway scores.

Features:
- Accepts pathway score matrix in either orientation (samples x pathways OR pathways x samples).
- Aligns to provided labels index and supports configurable label column.
- Periodically evaluates a linear probe on latent embeddings.
- Saves model state dict, training history, latent embeddings, and probe metrics.
"""
from __future__ import annotations
import argparse
import pathlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
# Note: Avoid relative imports here to allow running as a standalone script.
from ..models.pathway_vae import PathwayVAE, VAEConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-scores", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-col", default="pam50_subtype", help="Column name in labels CSV (default: pam50_subtype)")
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--probe-interval", type=int, default=5)
    ap.add_argument("--outdir", default="models/vae")
    return ap.parse_args()


def main():
    args = parse_args()
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_parquet(args.pathway_scores)  # accepts either orientation
    labels_ser = pd.read_csv(args.labels, index_col=0)[args.label_col].astype(str)

    # Auto-detect matrix orientation:
    # If columns look like sample IDs (max overlap), keep; else if index matches, transpose; else choose the axis with more overlap.
    overlap_cols = len(scores.columns.intersection(labels_ser.index))
    overlap_idx = len(scores.index.intersection(labels_ser.index))
    if overlap_cols == 0 and overlap_idx == 0:
        raise ValueError(
            "Could not align pathway scores to labels: neither index nor columns overlap with label indices."
        )

    if overlap_cols >= overlap_idx:
        # scores columns are samples (pathways x samples) -> transpose to samples x pathways for torch
        aligned_samples = scores.columns.intersection(labels_ser.index)
        scores = scores[aligned_samples]
        labels_ser = labels_ser.loc[aligned_samples]
        X_df = scores.T  # samples x pathways
    else:
        # scores index are samples (samples x pathways) -> already samples x pathways
        aligned_samples = scores.index.intersection(labels_ser.index)
        scores = scores.loc[aligned_samples]
        labels_ser = labels_ser.loc[aligned_samples]
        X_df = scores

    # To torch tensor
    X = torch.tensor(X_df.values, dtype=torch.float32)
    dataset = TensorDataset(X)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    cfg = VAEConfig(input_dim=X.shape[1], latent_dim=args.latent_dim, beta=args.beta)
    model = PathwayVAE(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for (batch,) in loader:
            optimizer.zero_grad()
            recon, mu, logvar, z = model(batch)
            loss_dict = model.loss_function(recon, batch, mu, logvar)
            loss_dict["loss"].backward()
            optimizer.step()
            losses.append({k: v.item() for k, v in loss_dict.items()})

        avg = {k: float(np.mean([d[k] for d in losses])) for k in losses[0].keys()}

        probe_f1 = None
        if epoch % args.probe_interval == 0:
            model.eval()
            with torch.no_grad():
                _, _, _, z_all = model(X)
            z_np = z_all.numpy()
            clf = LogisticRegression(max_iter=1000, multi_class="multinomial")
            clf.fit(z_np, labels_ser.values)
            pred = clf.predict(z_np)
            probe_f1 = f1_score(labels_ser.values, pred, average="macro")
            avg["probe_macro_f1"] = probe_f1

        history.append({"epoch": epoch, **avg})
        if epoch % 10 == 0 or probe_f1 is not None:
            print(f"Epoch {epoch}: loss={avg['loss']:.4f} recon={avg['recon']:.4f} kld={avg['kld']:.4f} probe={probe_f1}")

    # Save artifacts
    # Save model and history
    torch.save(model.state_dict(), outdir / "pathway_vae.pt")
    (outdir / "training_history.json").write_text(json.dumps(history, indent=2))

    # Save final embeddings and linear-probe metrics
    model.eval()
    with torch.no_grad():
        _, _, _, z_all = model(X)
    z_np = z_all.numpy()
    emb_df = pd.DataFrame(z_np, index=X_df.index, columns=[f"z{i}" for i in range(z_np.shape[1])])
    emb_df.to_parquet(outdir / "embeddings.parquet")

    clf = LogisticRegression(max_iter=1000, multi_class="multinomial")
    clf.fit(z_np, labels_ser.values)
    pred = clf.predict(z_np)
    probe_report = classification_report(labels_ser.values, pred, output_dict=True)
    (outdir / "probe_metrics.json").write_text(json.dumps({
        "macro_f1": float(f1_score(labels_ser.values, pred, average="macro")),
        "report": probe_report,
        "n_samples": int(X_df.shape[0]),
        "n_features": int(X_df.shape[1]),
        "latent_dim": int(z_np.shape[1]),
    }, indent=2))

    print("VAE training complete. Artifacts saved.")


if __name__ == "__main__":
    main()
