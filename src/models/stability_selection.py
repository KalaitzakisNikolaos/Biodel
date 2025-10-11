"""Stability selection skeleton for Elastic Net.

Approach:
- Repeatedly subsample the dataset (bootstrap without replacement: sample_fraction)
- Fit Elastic Net with best hyperparameters (or a fixed C / l1_ratio)
- Record which features have non-zero coefficients per iteration
- Aggregate selection frequencies

Later additions:
- Parallelization (joblib)
- Different regularization strengths per bootstrap (optional)
- Statistical thresholding (Meinshausen & Bühlmann bounds)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample


@dataclass
class StabilityConfig:
    n_bootstraps: int = 100
    sample_fraction: float = 0.8
    C: float = 1.0
    l1_ratio: float = 0.5
    random_state: int = 42


def run_stability_selection(X: pd.DataFrame, y: pd.Series, config: StabilityConfig) -> Dict[str, Any]:
    rng = np.random.default_rng(config.random_state)
    feature_names = X.columns.to_list()
    counts = np.zeros(len(feature_names), dtype=int)

    n_samples = int(config.sample_fraction * X.shape[0])

    for b in range(config.n_bootstraps):
        idx = rng.choice(X.index, size=n_samples, replace=False)
        X_sub = X.loc[idx]
        y_sub = y.loc[idx]
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            multi_class="multinomial",
            max_iter=3000,
            C=config.C,
            l1_ratio=config.l1_ratio,
            n_jobs=-1,
            random_state= rng.integers(0, 1_000_000)
        )
        model.fit(X_sub, y_sub)
        coef = model.coef_.mean(axis=0)  # average across classes
        selected = np.flatnonzero(coef != 0)
        counts[selected] += 1

    frequencies = counts / config.n_bootstraps
    stability_df = pd.DataFrame({
        "feature": feature_names,
        "frequency": frequencies
    }).sort_values("frequency", ascending=False)

    return {
        "stability": stability_df,
        "config": config,
    }
