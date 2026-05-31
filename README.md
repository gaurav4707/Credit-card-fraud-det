# 💳 FraudGuard — Production-Grade Credit Card Fraud Detection

A complete, industry-quality ML application: clean pipeline, modern PyQt5 dashboard,
full explainability, batch prediction, and model logging.

---

## 📁 Project Structure

```
fraud_detection/
├── config.py          # All constants, paths, hyperparameters
├── model_utils.py     # ML pipeline: data loading, training, inference
├── utils.py           # Validation, export, explanation helpers
├── gui.py             # Modern PyQt5 dashboard
├── train.py           # CLI training script
│
├── data/
│   └── creditcard.csv
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── logs/
│   ├── training_log.json
│   ├── prediction_history.csv
│   └── evaluation.png
└── exports/
    └── batch_predictions_*.csv
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install scikit-learn imbalanced-learn shap joblib pandas numpy \
            matplotlib PyQt5 xgboost
```

### 2. Place your data
```bash
cp creditcard.csv data/
```

### 3. Train the model
```bash
# Default (RandomForest, 5-fold CV)
python train.py

# Faster (skip CV)
python train.py --no-cv

# XGBoost (recommended if installed)
python train.py --xgb

# Show plots interactively
python train.py --plot
```

### 4. Launch the GUI
```bash
python gui.py
```

---

## 🐛 Bugs Fixed vs Original

| # | Issue | Fix |
|---|-------|-----|
| 1 | **Data leakage** — SMOTE ran outside the pipeline so synthetic samples could influence validation | SMOTE is now inside `ImbPipeline`, only runs on training folds |
| 2 | **Leaky scaler** — scaler was fit on all training data before CV | Scaler is also inside the pipeline |
| 3 | **Threshold = 0.5** — always bad for imbalanced data | F-beta threshold sweep picks optimal operating point |
| 4 | **KNN on 284k rows** — O(n) predict time, ~30s per batch | Removed; RandomForest + optional XGBoost |
| 5 | **No cross-validation** | Stratified 5-fold CV with PR-AUC as primary metric |
| 6 | **SHAP crash** — `shap_values[1][0]` fails for non-RF models | Robust extraction with list/array check + fallback |
| 7 | **Module-level model load** — crash on import if `model.pkl` missing | Lazy load inside `FraudPredictor.__init__` with clear error |
| 8 | **No input validation** | `validate_transaction_inputs()` checks every field |
| 9 | **No batch error handling** | Worker thread + proper exception propagation |
| 10 | **No prediction logging** | Every prediction appended to CSV history |

---

## 🧠 ML Improvements

- **Pipeline**: `StandardScaler → SMOTE → RandomForest` (or XGBoost) in a single `ImbPipeline`
- **SMOTE**: `sampling_strategy=0.5` (minority → 50% of majority) instead of full balance, preserves natural signal
- **Threshold tuning**: F2 score sweep (recall-weighted) — appropriate because missing fraud costs more
- **Evaluation**: ROC-AUC, PR-AUC (primary), F1, confusion matrix, full classification report
- **Cross-validation**: Stratified 5-fold on training set only
- **Model logging**: JSON log per training run with timestamp, params, all metrics

---

## 🎨 GUI Features

- **4-tab dashboard**: Overview, Single Check, Batch Upload, History
- **Dark/light mode** toggle
- **Single prediction**: SHAP waterfall bar chart + textual explanation
- **Batch prediction**: Background thread (UI stays responsive), ROC + confusion matrix, CSV download
- **KPI cards**: Session counts, fraud rate
- **Input validation**: Field-by-field error messages before any API call
- **Feature importance chart**: Global model overview on the dashboard

---

## 📊 Recommended Metrics Priority

For fraud detection, **PR-AUC > ROC-AUC**. Because the dataset is ~0.17%
fraud, a model that predicts everything as legitimate gets 99.83% accuracy and
a decent ROC-AUC. PR-AUC penalises this correctly.

Typical targets on this dataset:
- PR-AUC  ≥ 0.80
- Recall  ≥ 0.85 (catch most real fraud)
- Precision ≥ 0.70 (keep false alarm rate manageable)
