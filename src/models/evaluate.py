"""Model diagnostics: metrics report + figures.

Reads the saved out-of-sample predictions and produces the credit-scoring
diagnostics that confirm model suitability:

    * AUC-ROC, KS, Gini for each learner on validation and test
    * decile gains / KS table
    * calibration, ROC, KS, confusion-matrix, score-distribution figures
    * PSI between the validation and test score distributions (stability)
    * feature-importance chart

Outputs ``reports/metrics.json`` and PNGs under ``reports/figures/``.

Run::

    python -m src.models.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import joblib  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve  # noqa: E402

from src.config import ensure_dirs, get_config  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.metrics import (classification_summary, ks_table,  # noqa: E402
                               population_stability_index)

log = get_logger("models.evaluate")

MODELS = {"p_logistic": "Logistic Regression", "p_xgboost": "XGBoost", "p_stacked": "Stacked"}
COLORS = {"Logistic Regression": "#4C78A8", "XGBoost": "#F58518", "Stacked": "#54A24B"}


def _save(fig_dir: Path, name: str):
    plt.tight_layout()
    plt.savefig(fig_dir / name, dpi=130, bbox_inches="tight")
    plt.close()
    log.info("  figure -> %s", name)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(pred: pd.DataFrame, cfg: dict) -> dict:
    thr = cfg["decision"]["approval_threshold"]
    out: dict = {"threshold": thr}
    for split in ("valid", "test"):
        d = pred[pred["dataset"] == split]
        out[split] = {nice: classification_summary(d["y_true"], d[col], thr)
                      for col, nice in MODELS.items()}

    test = pred[pred["dataset"] == "test"]
    valid = pred[pred["dataset"] == "valid"]
    out["psi_valid_to_test_stacked"] = population_stability_index(
        valid["p_stacked"], test["p_stacked"])
    out["ks_table_test_stacked"] = ks_table(test["y_true"], test["p_stacked"]).round(4).to_dict("records")
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_roc(test: pd.DataFrame, fig_dir: Path):
    plt.figure(figsize=(6, 5))
    for col, nice in MODELS.items():
        fpr, tpr, _ = roc_curve(test["y_true"], test[col])
        auc = np.trapezoid(tpr, fpr)
        plt.plot(fpr, tpr, label=f"{nice} (AUC={auc:.3f})", color=COLORS[nice])
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC - Test Set"); plt.legend(loc="lower right")
    _save(fig_dir, "roc_curves_test.png")


def plot_ks(test: pd.DataFrame, fig_dir: Path):
    d = test.sort_values("p_stacked", ascending=False).reset_index(drop=True)
    cum_bad = (d["y_true"].cumsum() / d["y_true"].sum())
    cum_good = ((1 - d["y_true"]).cumsum() / (1 - d["y_true"]).sum())
    x = np.linspace(0, 1, len(d))
    ks_idx = (cum_bad - cum_good).abs().idxmax()
    plt.figure(figsize=(6, 5))
    plt.plot(x, cum_bad.values, label="Cumulative % Bad", color="#E45756")
    plt.plot(x, cum_good.values, label="Cumulative % Good", color="#4C78A8")
    plt.vlines(x[ks_idx], cum_good.iloc[ks_idx], cum_bad.iloc[ks_idx],
               color="black", linestyles="dotted",
               label=f"KS = {abs(cum_bad.iloc[ks_idx]-cum_good.iloc[ks_idx]):.3f}")
    plt.xlabel("Population sorted by risk (high -> low)"); plt.ylabel("Cumulative proportion")
    plt.title("Kolmogorov-Smirnov - Stacked (Test)"); plt.legend(loc="lower right")
    _save(fig_dir, "ks_curve_test.png")


def plot_calibration(test: pd.DataFrame, fig_dir: Path):
    plt.figure(figsize=(6, 5))
    frac_pos, mean_pred = calibration_curve(test["y_true"], test["p_stacked"], n_bins=10)
    plt.plot(mean_pred, frac_pos, "o-", color="#54A24B", label="Stacked")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    plt.xlabel("Mean predicted PD"); plt.ylabel("Observed default rate")
    plt.title("Calibration - Stacked (Test)"); plt.legend(loc="upper left")
    _save(fig_dir, "calibration_test.png")


def plot_confusion(test: pd.DataFrame, cfg: dict, fig_dir: Path):
    thr = cfg["decision"]["approval_threshold"]
    y_pred = (test["p_stacked"] >= thr).astype(int)
    plt.figure(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        test["y_true"], y_pred, display_labels=["Repaid", "Default"],
        cmap="Blues", colorbar=False, ax=plt.gca())
    plt.title(f"Confusion Matrix - Stacked (PD >= {thr})")
    _save(fig_dir, "confusion_matrix_test.png")


def plot_score_distribution(test: pd.DataFrame, fig_dir: Path):
    plt.figure(figsize=(6, 5))
    for label, name, color in [(0, "Repaid", "#4C78A8"), (1, "Default", "#E45756")]:
        vals = test.loc[test["y_true"] == label, "p_stacked"]
        plt.hist(vals, bins=40, alpha=0.6, density=True, label=name, color=color)
    plt.xlabel("Predicted probability of default"); plt.ylabel("Density")
    plt.title("Predicted PD by actual outcome - Stacked (Test)"); plt.legend()
    _save(fig_dir, "score_distribution_test.png")


def plot_gains(test: pd.DataFrame, fig_dir: Path):
    tbl = ks_table(test["y_true"], test["p_stacked"])
    plt.figure(figsize=(7, 4))
    plt.bar(tbl["decile"], tbl["bad_rate"] * 100, color="#72B7B2")
    overall = test["y_true"].mean() * 100
    plt.axhline(overall, color="black", ls="--", label=f"Portfolio avg ({overall:.1f}%)")
    plt.xlabel("Risk decile (1 = highest predicted risk)"); plt.ylabel("Actual default rate (%)")
    plt.title("Gains by risk decile - Stacked (Test)"); plt.legend()
    _save(fig_dir, "gains_by_decile_test.png")


def plot_model_comparison(metrics: dict, fig_dir: Path):
    names = list(COLORS)
    aucs = [metrics["test"][n]["auc"] for n in names]
    kss = [metrics["test"][n]["ks"] for n in names]
    x = np.arange(len(names))
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, aucs, 0.4, label="AUC", color="#4C78A8")
    plt.bar(x + 0.2, kss, 0.4, label="KS", color="#F58518")
    for i, (a, k) in enumerate(zip(aucs, kss)):
        plt.text(i - 0.2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        plt.text(i + 0.2, k + 0.01, f"{k:.3f}", ha="center", fontsize=8)
    plt.xticks(x, names); plt.ylim(0, 1); plt.ylabel("Score")
    plt.title("Model comparison - Test"); plt.legend()
    _save(fig_dir, "model_comparison.png")


def plot_feature_importance(cfg: dict, fig_dir: Path):
    try:
        bundle = joblib.load(cfg["paths"]["model_file"])
        xgb_pipe = bundle["model"].named_estimators_["xgb"]
        names = xgb_pipe.named_steps["pre"].get_feature_names_out()
        imp = xgb_pipe.named_steps["clf"].feature_importances_
        s = pd.Series(imp, index=names).sort_values(ascending=False).head(20)[::-1]
        plt.figure(figsize=(7, 6))
        plt.barh(s.index, s.values, color="#B279A2")
        plt.xlabel("XGBoost gain importance"); plt.title("Top 20 features - XGBoost")
        _save(fig_dir, "feature_importance.png")
    except Exception as exc:  # pragma: no cover
        log.warning("Skipped feature importance: %s", exc)


def main():
    cfg = get_config()
    ensure_dirs()
    fig_dir = Path(cfg["paths"]["figures"])
    pred = pd.read_parquet(cfg["paths"]["predictions"])
    test = pred[pred["dataset"] == "test"]

    metrics = compute_metrics(pred, cfg)
    with open(cfg["paths"]["metrics"], "w") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("Saved metrics -> %s", cfg["paths"]["metrics"])
    for name in COLORS:
        m = metrics["test"][name]
        log.info("[test] %-22s AUC=%.4f KS=%.4f Gini=%.4f", name, m["auc"], m["ks"], m["gini"])
    log.info("PSI (valid->test, stacked) = %.4f", metrics["psi_valid_to_test_stacked"])

    log.info("Rendering figures ...")
    plot_roc(test, fig_dir)
    plot_ks(test, fig_dir)
    plot_calibration(test, fig_dir)
    plot_confusion(test, cfg, fig_dir)
    plot_score_distribution(test, fig_dir)
    plot_gains(test, fig_dir)
    plot_model_comparison(metrics, fig_dir)
    plot_feature_importance(cfg, fig_dir)
    return metrics


if __name__ == "__main__":
    main()
