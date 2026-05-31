"""
train.py — Standalone training script (replaces the Jupyter notebook).

Run:
    python train.py                              # default settings
    python train.py --data data/creditcard.csv   # explicit path
    python train.py --xgb                        # use XGBoost
    python train.py --no-cv                      # skip 5-fold CV (faster)
    python train.py --plot                       # show matplotlib plots

Output
──────
models/model.pkl       — trained classifier
models/scaler.pkl      — fitted StandardScaler
models/feature_names.pkl
logs/training_log.json — appended with each run's metrics
"""

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # safe default; override with --plot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
)

from model_utils import train
from config import DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def plot_results(metrics: dict, show: bool = False):
    """Draw ROC, PR, and confusion-matrix figures and save to logs/."""
    from config import LOG_DIR

    y_test = metrics["_y_test"]
    y_prob = metrics["_y_prob"]
    thresh = metrics["threshold"]
    y_pred = (y_prob >= thresh).astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Model Evaluation", fontsize=14, fontweight="bold")

    # ROC
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[0], name="RF/XGB")
    axes[0].set_title(f"ROC Curve  (AUC = {metrics['roc_auc']:.4f})")

    # Precision-Recall
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=axes[1])
    axes[1].set_title(f"Precision-Recall  (AP = {metrics['pr_auc']:.4f})")

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Legit", "Fraud"],
        ax=axes[2], colorbar=False, cmap="Blues"
    )
    axes[2].set_title(f"Confusion Matrix  (threshold = {thresh:.2f})")

    plt.tight_layout()
    out = Path(LOG_DIR) / "evaluation.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    log.info("Evaluation figure saved → %s", out)

    if show:
        plt.show()
    plt.close(fig)


def print_report(metrics: dict):
    print("\n" + "─" * 55)
    print("  TRAINING COMPLETE")
    print("─" * 55)
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC    : {metrics['pr_auc']:.4f}")
    print(f"  F1 score  : {metrics['f1']:.4f}")
    print(f"  Threshold : {metrics['threshold']:.2f}")
    print(f"  Train time: {metrics['train_time_s']:.1f} s")

    if metrics.get("cv"):
        print("\n  Cross-validation (5-fold on training set):")
        for k, v in metrics["cv"].items():
            print(f"    {k:<12}: {v['mean']:.4f} ± {v['std']:.4f}")

    print("\n  Classification Report:")
    for label, row in metrics["report"].items():
        if isinstance(row, dict):
            print(f"    {label:<14}: precision={row['precision']:.3f}  "
                  f"recall={row['recall']:.3f}  f1={row['f1-score']:.3f}  "
                  f"support={row['support']:.0f}")
    print("─" * 55 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",  default=str(DATA_DIR / "creditcard.csv"))
    parser.add_argument("--xgb",   action="store_true")
    parser.add_argument("--no-cv", action="store_true")
    parser.add_argument("--plot",  action="store_true")
    args = parser.parse_args()

    if args.plot:
        matplotlib.use("TkAgg")   # switch to interactive backend for --plot

    metrics = train(
        data_path=args.data,
        run_cv=not args.no_cv,
        use_xgb=args.xgb,
    )

    print_report(metrics)
    plot_results(metrics, show=args.plot)
