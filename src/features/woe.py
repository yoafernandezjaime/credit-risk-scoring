"""Weight-of-Evidence (WOE) and Information Value (IV).

Standard credit-scoring tools for ranking a predictor's separation power and
(optionally) re-expressing it on a monotonic log-odds scale.

    WOE_bin = ln( %good_in_bin / %bad_in_bin )
    IV      = sum_bins ( (%good - %bad) * WOE )

Conventional IV strength bands: <0.02 useless, 0.02-0.1 weak,
0.1-0.3 medium, 0.3-0.5 strong, >0.5 suspiciously strong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def iv_strength(iv: float) -> str:
    if np.isnan(iv):
        return "n/a"
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious"


def _bin_feature(series: pd.Series, max_bins: int) -> pd.Series:
    """Quantile-bin numerics with many levels; treat everything else as discrete."""
    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > max_bins:
        try:
            binned = pd.qcut(series, q=max_bins, duplicates="drop")
        except ValueError:
            binned = pd.cut(series, bins=max_bins)
        values = binned.astype("object")
    else:
        values = series.astype("object")
    # explicit mask assignment avoids pandas' fillna downcasting warning
    return pd.Series(np.where(pd.isna(values), "Missing", values), index=series.index)


def compute_woe_iv(df: pd.DataFrame, feature: str, target: str,
                   max_bins: int = 6) -> tuple[pd.DataFrame, float]:
    """Return the per-bin WOE table and the feature's total IV."""
    work = pd.DataFrame({"bin": _bin_feature(df[feature], max_bins), "y": df[target]})
    grp = work.groupby("bin", observed=True)["y"].agg(n="count", bad="sum")
    grp["good"] = grp["n"] - grp["bad"]
    grp["dist_good"] = (grp["good"] / grp["good"].sum()).clip(lower=EPS)
    grp["dist_bad"] = (grp["bad"] / grp["bad"].sum()).clip(lower=EPS)
    grp["woe"] = np.log(grp["dist_good"] / grp["dist_bad"])
    grp["iv_bin"] = (grp["dist_good"] - grp["dist_bad"]) * grp["woe"]
    grp["bad_rate"] = grp["bad"] / grp["n"]
    return grp.reset_index(), float(grp["iv_bin"].sum())


def information_value_report(df: pd.DataFrame, features: list[str], target: str,
                            max_bins: int = 6) -> pd.DataFrame:
    """Rank every candidate feature by IV."""
    rows = []
    for feat in features:
        try:
            _, iv = compute_woe_iv(df, feat, target, max_bins)
            rows.append({"feature": feat, "iv": round(iv, 4), "strength": iv_strength(iv)})
        except Exception as exc:  # pragma: no cover - defensive
            rows.append({"feature": feat, "iv": np.nan, "strength": f"error: {exc}"})
    return (pd.DataFrame(rows)
            .sort_values("iv", ascending=False, na_position="last")
            .reset_index(drop=True))
