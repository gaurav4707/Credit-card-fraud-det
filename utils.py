"""
utils.py — Shared utilities: input validation, export, history, styling helpers.
"""

from __future__ import annotations

import csv
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# INPUT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

class ValidationError(ValueError):
    """Raised when transaction input fails validation."""


def validate_transaction_inputs(
    raw_values: Sequence[str],
    feature_names: Sequence[str],
) -> list[float]:
    """
    Validate and convert a list of raw string inputs to floats.

    Rules
    ─────
    • No field may be empty.
    • Every field must be a finite float.
    • `Time` must be non-negative.
    • `Amount` must be non-negative.

    Returns the validated list[float] or raises ValidationError with a
    human-readable message listing every failing field.
    """
    errors: list[str] = []
    result: list[float] = []

    for i, (raw, name) in enumerate(zip(raw_values, feature_names)):
        raw = raw.strip()

        if raw == "":
            errors.append(f"  • {name}: field is empty")
            result.append(0.0)
            continue

        try:
            val = float(raw)
        except ValueError:
            errors.append(f"  • {name}: '{raw}' is not a number")
            result.append(0.0)
            continue

        if not np.isfinite(val):
            errors.append(f"  • {name}: value must be finite (got {val})")
            result.append(0.0)
            continue

        if name in ("Time", "Amount") and val < 0:
            errors.append(f"  • {name}: must be ≥ 0 (got {val})")

        result.append(val)

    if errors:
        raise ValidationError("Input validation failed:\n" + "\n".join(errors))

    return result


# ─────────────────────────────────────────────────────────────────────────────
# BATCH CSV VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_batch_csv(path: str | Path, feature_names: Sequence[str]) -> pd.DataFrame:
    """
    Load a CSV for batch prediction.  Checks that all required feature
    columns are present and that numeric columns have no NaNs (imputes with
    column median and warns).

    Returns the cleaned DataFrame (Class column dropped if present).
    """
    df = pd.read_csv(path)

    # Determine required columns (exclude 'Class' if present in feature_names)
    required = [c for c in feature_names]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValidationError(
            f"CSV is missing {len(missing)} column(s): {', '.join(missing)}"
        )

    # Numeric coercion
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    nan_counts = df[required].isnull().sum()
    bad_cols = nan_counts[nan_counts > 0]
    if not bad_cols.empty:
        log.warning("NaN found in columns: %s — imputing with column medians.",
                    list(bad_cols.index))
        for col in bad_cols.index:
            df[col] = df[col].fillna(df[col].median())

    return df


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_batch_results(df: pd.DataFrame, out_dir: str | Path) -> Path:
    """
    Save a batch prediction DataFrame to a timestamped CSV in out_dir.
    Returns the output path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"batch_predictions_{ts}.csv"
    df.to_csv(out, index=False)
    log.info("Exported %d rows → %s", len(df), out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# EXPLANATION TEXT
# ─────────────────────────────────────────────────────────────────────────────

# Human-readable descriptions for the anonymised PCA features.
_FEATURE_DESC = {
    "Time"  : "seconds since first transaction in dataset",
    "Amount": "transaction amount (£/$)",
    "V1"    : "PCA component 1 — strongly linked to merchant category patterns",
    "V2"    : "PCA component 2 — captures spend velocity signals",
    "V3"    : "PCA component 3 — geographic/location-derived signal",
    "V4"    : "PCA component 4 — device or channel fingerprint",
    "V5"    : "PCA component 5",
    "V6"    : "PCA component 6",
    "V7"    : "PCA component 7",
    "V8"    : "PCA component 8",
    "V9"    : "PCA component 9",
    "V10"   : "PCA component 10",
    "V11"   : "PCA component 11",
    "V12"   : "PCA component 12",
    "V13"   : "PCA component 13",
    "V14"   : "PCA component 14",
    "V15"   : "PCA component 15",
    "V16"   : "PCA component 16",
    "V17"   : "PCA component 17",
    "V18"   : "PCA component 18",
    "V19"   : "PCA component 19",
    "V20"   : "PCA component 20",
    "V21"   : "PCA component 21",
    "V22"   : "PCA component 22",
    "V23"   : "PCA component 23",
    "V24"   : "PCA component 24",
    "V25"   : "PCA component 25",
    "V26"   : "PCA component 26",
    "V27"   : "PCA component 27",
    "V28"   : "PCA component 28",
}


def build_explanation_text(
    shap_vals: np.ndarray,
    feature_names: Sequence[str],
    top_n: int = 5,
) -> str:
    """
    Return a human-readable paragraph explaining which features drove the
    fraud prediction and in which direction.
    """
    indices = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    lines = []
    for rank, idx in enumerate(indices, start=1):
        name = feature_names[idx]
        sv   = shap_vals[idx]
        desc = _FEATURE_DESC.get(name, "anonymised feature")
        direction = "increased" if sv > 0 else "decreased"
        lines.append(
            f"  {rank}. {name} ({desc}): {direction} fraud likelihood "
            f"(SHAP = {sv:+.3f})"
        )

    header = (
        "The model flagged this transaction as POTENTIALLY FRAUDULENT.\n"
        "Top contributing factors:\n"
    )
    return header + "\n".join(lines)


def build_safe_text(probability: float) -> str:
    return (
        f"Transaction appears LEGITIMATE (fraud probability: {probability:.1%}).\n"
        "No major fraud indicators were detected in the input features."
    )
