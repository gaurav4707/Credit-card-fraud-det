"""
config.py — Central configuration for the Fraud Detection application.
All paths, hyperparameters, and constants live here so nothing is hardcoded
elsewhere in the codebase.
"""

import os
from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_DIR  = BASE_DIR / "models"
LOG_DIR    = BASE_DIR / "logs"
DATA_DIR   = BASE_DIR / "data"
EXPORT_DIR = BASE_DIR / "exports"

for _d in (MODEL_DIR, LOG_DIR, DATA_DIR, EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Artifact file paths ───────────────────────────────────────────────────────
MODEL_PATH       = MODEL_DIR / "model.pkl"
SCALER_PATH      = MODEL_DIR / "scaler.pkl"
FEATURE_PATH     = MODEL_DIR / "feature_names.pkl"
HISTORY_PATH     = LOG_DIR   / "prediction_history.csv"
TRAIN_LOG_PATH   = LOG_DIR   / "training_log.json"

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_PATH        = DATA_DIR  / "creditcard.csv"
TARGET_COL       = "Class"
TEST_SIZE        = 0.20          # 80/20 split
RANDOM_STATE     = 42

# ── Model hyperparameters (RandomForest) ──────────────────────────────────────
RF_PARAMS = {
    "n_estimators"      : 300,
    "max_depth"         : 12,
    "min_samples_leaf"  : 2,
    "class_weight"      : "balanced",   # extra safety net beyond SMOTE
    "n_jobs"            : -1,
    "random_state"      : RANDOM_STATE,
}

# ── SMOTE ─────────────────────────────────────────────────────────────────────
SMOTE_PARAMS = {
    "sampling_strategy" : 0.5,          # minority becomes 50 % of majority
    "random_state"      : RANDOM_STATE,
    "k_neighbors"       : 5,
}

# ── Threshold tuning ─────────────────────────────────────────────────────────
# Operating at 0.5 on imbalanced fraud data is naïve.
# After training, we sweep thresholds and pick the one that maximises F2
# (recall-weighted, because missing fraud is worse than a false alarm).
DEFAULT_THRESHOLD = 0.35

# ── UI ────────────────────────────────────────────────────────────────────────
APP_TITLE   = "Fraud Detection Dashboard"
APP_VERSION = "2.0.0"
WINDOW_W    = 1200
WINDOW_H    = 820

PALETTE_LIGHT = {
    "bg"         : "#F8FAFC",   # lighter background
    "sidebar"    : "#0F172A",   # deeper contrast
    "card"       : "#FFFFFF",
    "accent"     : "#2563EB",   # richer blue
    "danger"     : "#DC2626",
    "success"    : "#16A34A",
    "text"       : "#0F172A",
    "muted"      : "#64748B",
    "border"     : "#E5E7EB",
}
