"""Survival analysis utilities skeleton.

Provides:
- fit_cox: Fit Cox proportional hazards model (lifelines)
- plot_km: Kaplan-Meier curves by group (clusters or subtypes)
"""
from __future__ import annotations
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib.pyplot as plt
from typing import List


def fit_cox(df: pd.DataFrame, time_col: str, event_col: str, covariates: List[str]):
    cph = CoxPHFitter()
    cph.fit(df[[time_col, event_col] + covariates], duration_col=time_col, event_col=event_col)
    return cph


def plot_km(df: pd.DataFrame, time_col: str, event_col: str, group_col: str, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    kmf = KaplanMeierFitter()
    for group, sub in df.groupby(group_col):
        kmf.fit(sub[time_col], event_observed=sub[event_col], label=str(group))
        kmf.plot(ax=ax)
    ax.set_xlabel("Time")
    ax.set_ylabel("Survival probability")
    ax.set_title(f"Kaplan-Meier by {group_col}")
    return ax
