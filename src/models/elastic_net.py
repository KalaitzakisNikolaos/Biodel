"""Elastic Net multinomial classification helper.

Provides a small wrapper to grid-search LogisticRegression with an elastic net
penalty for multi-class (PAM50) prediction, returning the fitted best model
and simple training metrics.

Used by `src/training/train_classifier.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Dict, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score


@dataclass
class ElasticNetConfig:
    l1_ratio_grid: Sequence[float]
    C_grid: Sequence[float]
    max_iter: int = 5000
    n_splits: int = 5
    n_jobs: int = -1
    random_state: int | None = 42


def _train_single(X: pd.DataFrame, y: pd.Series, C: float, l1_ratio: float, max_iter: int, random_state: int | None) -> LogisticRegression:
    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        multi_class="multinomial",
        l1_ratio=l1_ratio,
        C=C,
        max_iter=max_iter,
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    model.fit(X, y)
    return model


def train_elastic_net(X: pd.DataFrame, y: pd.Series, cfg: ElasticNetConfig) -> Dict[str, Any]:
    """Grid-search over (C, l1_ratio) with StratifiedKFold.

    Returns dict with keys:
      - model: fitted best LogisticRegression
      - best_params: {C, l1_ratio}
      - cv_results: list of per-combo scores
      - metrics_train: training set performance for best model
    """
    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)

    best_score = -np.inf
    best_model: LogisticRegression | None = None
    best_params: Dict[str, float] | None = None
    cv_results = []

    for C in cfg.C_grid:
        for l1 in cfg.l1_ratio_grid:
            fold_scores = []
            for train_idx, val_idx in skf.split(X, y):
                X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
                try:
                    model = _train_single(X_tr, y_tr, C=C, l1_ratio=l1, max_iter=cfg.max_iter, random_state=cfg.random_state)
                except Exception:
                    # In rare cases solver may fail to converge early; skip
                    continue
                preds = model.predict(X_va)
                macro_f1 = f1_score(y_va, preds, average="macro")
                fold_scores.append(macro_f1)
            if not fold_scores:
                continue
            mean_score = float(np.mean(fold_scores))
            cv_results.append({"C": C, "l1_ratio": l1, "macro_f1": mean_score})
            if mean_score > best_score:
                best_score = mean_score
                # retrain on full data with these params
                best_model = _train_single(X, y, C=C, l1_ratio=l1, max_iter=cfg.max_iter, random_state=cfg.random_state)
                best_params = {"C": C, "l1_ratio": l1}

    if best_model is None or best_params is None:
        raise RuntimeError("Elastic Net search failed; no successful model was trained.")

    y_pred = best_model.predict(X)
    metrics_train = {
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
    }
    # AUROC (OvR) only if >2 classes and probability support
    if len(np.unique(y)) > 2:
        try:
            proba = best_model.predict_proba(X)
            metrics_train["auroc_ovr"] = roc_auc_score(y, proba, multi_class="ovr")
        except Exception:
            pass

    return {
        "model": best_model,
        "best_params": best_params,
        "cv_results": cv_results,
        "metrics_train": metrics_train,
    }
"""Elastic Net multiclass classification helper.

Provides a function to train and evaluate an Elastic Net (logistic regression) model
with cross-validation and optional probability calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score


@dataclass
class ElasticNetConfig:
    l1_ratio_grid: List[float]
    C_grid: List[float]
    max_iter: int = 5000
    n_splits: int = 5
    n_jobs: int = -1
    scoring: str = "f1_macro"


def train_elastic_net(X: pd.DataFrame, y: pd.Series, config: ElasticNetConfig) -> Dict[str, Any]:
    param_grid = {
        "l1_ratio": config.l1_ratio_grid,
        "C": config.C_grid,
    }
    base = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        multi_class="multinomial",
        max_iter=config.max_iter,
        n_jobs=config.n_jobs,
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=42)
    grid = GridSearchCV(
        base,
        param_grid=param_grid,
        cv=cv,
        scoring=config.scoring,
        n_jobs=config.n_jobs,
        refit=True,
        verbose=1,
    )
    grid.fit(X, y)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X)

    # Macro F1
    macro_f1 = f1_score(y, y_pred, average="macro")
    bal_acc = balanced_accuracy_score(y, y_pred)

    # One-vs-rest AUROC (guard for single class edge cases)
    try:
        proba = best_model.predict_proba(X)
        auroc_ovr = roc_auc_score(y, proba, multi_class="ovr")
    except Exception:
        auroc_ovr = np.nan

    return {
        "best_params": grid.best_params_,
        "cv_results": grid.cv_results_,
        "model": best_model,
        "metrics_train": {
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "auroc_ovr": auroc_ovr,
        },
    }
