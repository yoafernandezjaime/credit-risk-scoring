"""Credit-risk evaluation metrics.

The diagnostics expected of a credit-scoring model:
    * AUC-ROC
    * Kolmogorov-Smirnov (KS) statistic
    * Gini coefficient (= 2*AUC - 1)
    * Population Stability Index (PSI) for score-drift monitoring
    * a decile gains / KS table
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def auc_score(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def gini_coefficient(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1."""
    return float(2.0 * roc_auc_score(y_true, y_score) - 1.0)


def ks_statistic(y_true, y_score) -> float:
    """Max separation between the cumulative good and bad score distributions."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score)})
    df = df.sort_values("s", ascending=False)
    total_bad = df["y"].sum()
    total_good = (1 - df["y"]).sum()
    if total_bad == 0 or total_good == 0:
        return 0.0
    cum_bad = (df["y"].cumsum() / total_bad).to_numpy()
    cum_good = ((1 - df["y"]).cumsum() / total_good).to_numpy()
    return float(np.max(np.abs(cum_bad - cum_good)))


def ks_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    """Decile gains/KS table, ordered from highest to lowest predicted risk."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score)})
    ranks = df["s"].rank(method="first", ascending=False)
    df["decile"] = pd.qcut(ranks, q=n_bins, labels=False) + 1
    grp = df.groupby("decile")
    out = pd.DataFrame({
        "min_prob": grp["s"].min(),
        "max_prob": grp["s"].max(),
        "n": grp["y"].count(),
        "bads": grp["y"].sum(),
    })
    out["goods"] = out["n"] - out["bads"]
    out["bad_rate"] = out["bads"] / out["n"]
    out["cum_bad_pct"] = (out["bads"].cumsum() / out["bads"].sum()) * 100
    out["cum_good_pct"] = (out["goods"].cumsum() / out["goods"].sum()) * 100
    out["ks"] = (out["cum_bad_pct"] - out["cum_good_pct"]).abs()
    return out.reset_index()


def population_stability_index(expected, actual, n_bins: int = 10) -> float:
    """PSI between a reference (expected) and a new (actual) score distribution."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    cuts[0], cuts[-1] = -np.inf, np.inf
    exp_pct = np.clip(np.histogram(expected, bins=cuts)[0] / len(expected), 1e-6, None)
    act_pct = np.clip(np.histogram(actual, bins=cuts)[0] / len(actual), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classification_summary(y_true, y_score, threshold: float = 0.5) -> Dict[str, float]:
    """One-stop dictionary of the headline metrics at a given cutoff."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "auc": auc_score(y_true, y_score),
        "gini": gini_coefficient(y_true, y_score),
        "ks": ks_statistic(y_true, y_score),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }
