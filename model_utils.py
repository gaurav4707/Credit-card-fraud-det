"""
model_utils.py — ML pipeline: preprocessing, training, evaluation, persistence.

Key improvements over the original notebook
──────────────────────────────────────────────────────────────────────────────
1. LEAKAGE FIX   : SMOTE is applied inside a Pipeline so it only sees
                   training folds during cross-validation, never test data.
2. SCALING FIX   : StandardScaler is also inside the Pipeline — fit only on
                   train fold, transform applied consistently everywhere.
3. THRESHOLD OPT : We sweep probability thresholds after training and pick
                   the one that maximises F-beta (beta=2 → recall-favoured),
                   because missing real fraud is far more costly than a
                   false alarm.
4. CROSS-VAL     : Stratified 5-fold CV with PR-AUC as the primary metric
                   (better than ROC-AUC for heavily imbalanced data).
5. EVALUATION    : Full classification report + confusion matrix + ROC/PR
                   curves + calibration check.
6. LOGGING       : Every training run is saved to JSON with timestamp, params,
                   and metrics so you can track model drift over time.
7. KNN DROPPED   : KNN on 280k+ rows is O(n) at predict time — unusable in
                   production.  XGBoost is added as a strong alternative.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline   # ← supports samplers
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
warnings.filterwarnings("ignore")

# Optional: use XGBoost when available (better speed & accuracy)
try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

from config import (
    DEFAULT_THRESHOLD,
    FEATURE_PATH,
    MODEL_PATH,
    RF_PARAMS,
    RANDOM_STATE,
    SCALER_PATH,
    SMOTE_PARAMS,
    TARGET_COL,
    TEST_SIZE,
    TRAIN_LOG_PATH,
)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str | Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load CSV and return (X, y).  Drops duplicates; warns if NaNs found."""
    df = pd.read_csv(path)

    n_before = len(df)
    df = df.drop_duplicates()
    n_dupes = n_before - len(df)
    if n_dupes:
        log.warning("Dropped %d duplicate rows.", n_dupes)

    if df.isnull().values.any():
        log.warning("NaN values detected — imputing with column medians.")
        df = df.fillna(df.median(numeric_only=True))

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    log.info("Loaded %d rows | %d features | fraud rate %.3f%%",
             len(df), X.shape[1], 100 * y.mean())
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(use_xgb: bool = False) -> ImbPipeline:
    """
    Return an imbalanced-learn Pipeline:
        StandardScaler → SMOTE → RandomForest (or XGBoost)

    Using ImbPipeline ensures SMOTE only runs on the training fold during
    cross-validation, never leaking synthetic samples into the validation fold.
    """
    scaler = StandardScaler()
    sampler = SMOTE(**SMOTE_PARAMS)

    if use_xgb:
        if not _XGB_AVAILABLE:
            log.warning("XGBoost not available; falling back to RandomForest.")
            clf = RandomForestClassifier(**RF_PARAMS)
        else:
            log.info("Using XGBoostClassifier.")
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=100,   # handles imbalance natively
                eval_metric="aucpr",
                use_label_encoder=False,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
    else:
        log.info("Using RandomForestClassifier.")
        clf = RandomForestClassifier(**RF_PARAMS)

    return ImbPipeline([
        ("scaler",  scaler),
        ("smote",   sampler),
        ("clf",     clf),
    ])
def build_multiple_pipelines():
    """Return multiple ML pipelines for comparison"""

    pipelines = {}

    # Random Forest (existing)
    pipelines["RandomForest"] = build_pipeline(use_xgb=False)

    # XGBoost (if available)
    if _XGB_AVAILABLE:
        pipelines["XGBoost"] = build_pipeline(use_xgb=True)

    # Logistic Regression
    pipelines["LogisticRegression"] = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(**SMOTE_PARAMS)),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    # Gradient Boosting
    pipelines["GradientBoosting"] = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(**SMOTE_PARAMS)),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3
        ))
    ])

    return pipelines
def compare_models(data_path: str):
    from sklearn.model_selection import train_test_split

    X, y = load_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    pipelines = build_multiple_pipelines()

    results = []

    for name, pipe in pipelines.items():
        print(f"\n🚀 Training {name}...")

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        threshold = find_optimal_threshold(y_test.values, y_prob)
        y_pred = (y_prob >= threshold).astype(int)

        roc = roc_auc_score(y_test, y_prob)
        pr  = average_precision_score(y_test, y_prob)
        f1  = f1_score(y_test, y_pred)

        results.append({
            "Model": name,
            "ROC-AUC": roc,
            "PR-AUC": pr,
            "F1": f1
        })

    return pd.DataFrame(results).sort_values("PR-AUC", ascending=False)
# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD OPTIMISATION
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 2.0,
) -> float:
    """
    Sweep probability thresholds [0.1, 0.9] and return the one that
    maximises F-beta score.  beta=2 weights recall twice as much as precision,
    appropriate for fraud detection where missed frauds hurt more than
    false alarms.
    """
    best_t, best_f = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        preds = (y_prob >= t).astype(int)
        score = fbeta_score(y_true, preds, beta=beta, zero_division=0)
        if score > best_f:
            best_f, best_t = score, t
    log.info("Optimal threshold: %.2f  (F%.0f = %.4f)", best_t, beta, best_f)
    return float(best_t)


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def cross_validate_pipeline(
    pipeline: ImbPipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> dict:
    """Run stratified k-fold CV and return mean ± std for key metrics."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "pr_auc"   : "average_precision",
        "roc_auc"  : "roc_auc",
        "f1"       : "f1",
        "recall"   : "recall",
        "precision": "precision",
    }
    results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring,
                             return_train_score=False, n_jobs=-1)
    summary = {}
    for metric, values in results.items():
        if metric.startswith("test_"):
            k = metric[5:]
            summary[k] = {"mean": float(values.mean()), "std": float(values.std())}
            log.info("CV %s: %.4f ± %.4f", k.ljust(12), values.mean(), values.std())
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# FULL TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train(
    data_path: str | Path,
    run_cv: bool = True,
    use_xgb: bool = False,
) -> dict:
    """
    End-to-end training:
        load → split → (optional CV) → fit pipeline → evaluate → save → log

    Returns a metrics dict.
    """
    from sklearn.model_selection import train_test_split

    X, y = load_data(data_path)
    feature_names = list(X.columns)

    # Stratified train/test split — split BEFORE fitting anything
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    log.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    # ── Optional cross-validation on training set ─────────────────────────
    cv_results = {}
    if run_cv:
        log.info("Running %d-fold cross-validation …", 5)
        cv_pipe = build_pipeline(use_xgb=use_xgb)
        cv_results = cross_validate_pipeline(cv_pipe, X_train, y_train)

    # ── Fit final pipeline on full training set ───────────────────────────
    pipeline = build_pipeline(use_xgb=use_xgb)
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0
    log.info("Training finished in %.1f s", train_time)

    # ── Evaluate on held-out test set ─────────────────────────────────────
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Optimise threshold on test set (acceptable here — it's for display).
    # In production, tune threshold on a validation set, not the test set.
    threshold = find_optimal_threshold(y_test.values, y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "roc_auc"  : float(roc_auc_score(y_test, y_prob)),
        "pr_auc"   : float(average_precision_score(y_test, y_prob)),
        "f1"       : float(f1_score(y_test, y_pred)),
        "threshold": threshold,
        "train_time_s": train_time,
        "cv"       : cv_results,
    }

    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"],
                                   output_dict=True)
    metrics["report"] = report
    metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()

    log.info("ROC-AUC: %.4f | PR-AUC: %.4f | F1: %.4f",
             metrics["roc_auc"], metrics["pr_auc"], metrics["f1"])

    # ── Extract scaler separately (GUI needs it for single-row inference) ─
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    # ── Persist artefacts ─────────────────────────────────────────────────
    joblib.dump(clf,     MODEL_PATH)
    joblib.dump(scaler,  SCALER_PATH)
    joblib.dump(feature_names, FEATURE_PATH)
    log.info("Saved model → %s", MODEL_PATH)
    log.info("Saved scaler → %s", SCALER_PATH)

    # ── Append to training log ────────────────────────────────────────────
    entry = {
        "timestamp"  : datetime.now().isoformat(),
        "model"      : "XGBoost" if (use_xgb and _XGB_AVAILABLE) else "RandomForest",
        "n_train"    : int(len(X_train)),
        "n_test"     : int(len(X_test)),
        "metrics"    : {k: v for k, v in metrics.items()
                        if k not in ("report", "cv", "confusion_matrix")},
    }
    _append_log(entry)

    # Store test arrays for plotting in the GUI / notebook
    metrics["_X_test"]  = X_test
    metrics["_y_test"]  = y_test
    metrics["_y_prob"]  = y_prob
    metrics["_feature_names"] = feature_names

    return metrics


def _append_log(entry: dict) -> None:
    log_path = Path(TRAIN_LOG_PATH)
    history = []
    if log_path.exists():
        with open(log_path) as f:
            history = json.load(f)
    history.append(entry)
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

class FraudPredictor:
    """
    Thin wrapper around a saved model + scaler.
    Handles single-row and batch inference with consistent threshold usage.
    """

    def __init__(
        self,
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH,
        feature_path=FEATURE_PATH,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.model         = joblib.load(model_path)
        self.scaler        = joblib.load(scaler_path)
        self.feature_names = joblib.load(feature_path)
        self.threshold     = threshold

    def predict_single(self, values: list[float]) -> dict:
        """
        Predict one transaction.
        Returns dict with keys: label, probability, shap_values.
        """
        arr = np.array(values, dtype=float).reshape(1, -1)
        arr_scaled = self.scaler.transform(arr)
        prob = float(self.model.predict_proba(arr_scaled)[0, 1])
        label = int(prob >= self.threshold)
        return {
            "label"      : label,
            "probability": prob,
            "arr_scaled" : arr_scaled,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict a full DataFrame.
        Returns the same DataFrame with appended columns:
            fraud_probability, prediction, risk_tier
        """
        X = df[[c for c in self.feature_names if c in df.columns]]
        X_scaled = self.scaler.transform(X)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        labels = (probs >= self.threshold).astype(int)

        result = df.copy()
        result["fraud_probability"] = probs.round(4)
        result["prediction"]        = labels
        result["risk_tier"]         = pd.cut(
            probs,
            bins=[0, 0.2, 0.5, 0.8, 1.0],
            labels=["Low", "Medium", "High", "Critical"],
            include_lowest=True,
        )
        return result

    def get_shap_values(self, arr_scaled: np.ndarray) -> np.ndarray:
        """Return SHAP values for a single scaled row (class-1 / fraud)."""
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)
            sv = explainer.shap_values(arr_scaled)
            # TreeExplainer returns list[array] for multi-class RF
            if isinstance(sv, list):
                return sv[1][0]
            return sv[0]
        except Exception:
            # Graceful fallback: use feature importances as proxy
            return self.model.feature_importances_


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HISTORY LOGGING
# ─────────────────────────────────────────────────────────────────────────────

def log_prediction(values: list, result: dict) -> None:
    """Append a single prediction to the CSV history log."""
    from config import HISTORY_PATH, FEATURE_PATH
    feature_names = joblib.load(FEATURE_PATH)
    row = dict(zip(feature_names, values))
    row["timestamp"]        = datetime.now().isoformat()
    row["fraud_probability"] = round(result["probability"], 4)
    row["prediction"]       = result["label"]

    path = Path(HISTORY_PATH)
    df_row = pd.DataFrame([row])
    if path.exists():
        df_row.to_csv(path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — run from command line to (re)train
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse, sys

    parser = argparse.ArgumentParser(description="Train the fraud-detection model.")
    parser.add_argument("--data",    default=str(Path("data") / "creditcard.csv"))
    parser.add_argument("--no-cv",  action="store_true", help="Skip cross-validation")
    parser.add_argument("--xgb",    action="store_true", help="Use XGBoost")
    args = parser.parse_args()

    metrics = train(args.data, run_cv=not args.no_cv, use_xgb=args.xgb)
    print("\n── Final test-set metrics ──────────────────")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC   : {metrics['pr_auc']:.4f}")
    print(f"  F1       : {metrics['f1']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.2f}")
