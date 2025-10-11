"""Train classifier script skeleton.

Loads processed feature matrix (pathway scores or gene expression), fits Elastic Net
(or future model), saves model artifact & metrics.
"""
from __future__ import annotations
import argparse
import pathlib
import joblib
import json
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from ..models.elastic_net import ElasticNetConfig, train_elastic_net


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--train", required=True, help="Training feature matrix (parquet)")
    ap.add_argument("--val", required=False, help="Validation feature matrix (parquet)")
    ap.add_argument("--y-train", required=True, help="Training labels CSV (with column 'label')")
    ap.add_argument("--outdir", default="models/elastic_net")
    ap.add_argument("--feature-type", default="pathways", choices=["pathways", "genes"])
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_parquet(args.train).T  # stored genes/pathways x samples -> transpose
    y_train = pd.read_csv(args.y_train, index_col=0)["label"]

    # Basic scaling (optionally skip if already standardized)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns)

    en_cfg = ElasticNetConfig(
        l1_ratio_grid=cfg["classification"]["elastic_net"]["l1_ratio_grid"],
        C_grid=cfg["classification"]["elastic_net"]["C_grid"],
        max_iter=cfg["classification"]["elastic_net"]["max_iter"],
        n_splits=cfg["classification"]["cv"]["n_splits"],
        n_jobs=cfg["classification"]["elastic_net"].get("n_jobs", -1),
    )

    result = train_elastic_net(X_train_scaled, y_train, en_cfg)

    # Persist artifacts
    joblib.dump(result["model"], outdir / "model.joblib")
    joblib.dump(scaler, outdir / "scaler.joblib")
    (outdir / "best_params.json").write_text(json.dumps(result["best_params"], indent=2))

    metrics_path = outdir / "metrics_train.json"
    metrics_path.write_text(json.dumps(result["metrics_train"], indent=2))

    print("Training complete. Metrics (train):", result["metrics_train"])


if __name__ == "__main__":
    main()
