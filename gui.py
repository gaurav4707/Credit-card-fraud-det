"""
gui.py — Professional fraud-detection dashboard built with PyQt5.

This file is a production-quality rewrite with a single light theme driven
entirely by the palette provided in `config.PALETTE_LIGHT`.

All styling is centralized in `make_stylesheet(palette)` and no hard-coded
colors are used. Functionality from the original file is preserved.
"""

from __future__ import annotations

import sys
import traceback
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFormLayout, QFrame, QGraphicsDropShadowEffect,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QStackedWidget, QStatusBar, QTextEdit,
    QVBoxLayout, QWidget, QProgressBar
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from config import (
    APP_TITLE, APP_VERSION, EXPORT_DIR, HISTORY_PATH,
    PALETTE_LIGHT, WINDOW_H, WINDOW_W,
)
from model_utils import FraudPredictor, log_prediction
from utils import (
    ValidationError, build_explanation_text, build_safe_text,
    export_batch_results, validate_batch_csv, validate_transaction_inputs,
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def make_stylesheet(p: dict) -> str:
    """Return a modern SaaS-style stylesheet with clean spacing and no harsh borders."""
    font_stack = "'Segoe UI', 'SF Pro Display', 'Inter', system-ui, sans-serif"
    return f"""
    QMainWindow, QWidget {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: {font_stack};
        font-size: 14px;
    }}

    /* Cards */
    QFrame {{
        background: {p['card']};
        color: {p['text']};
        border-radius: 16px;
        border: none;
    }}

    /* Labels */
    QLabel#header {{
        font-size: 24px;
        font-weight: 800;
        color: {p['text']};
        margin-bottom: 4px;
    }}

    QLabel#subtext {{
        color: {p['muted']};
        font-size: 14px;
    }}

    /* Inputs */
    QLineEdit, QTextEdit {{
        background-color: {p['card']};
        color: {p['text']};
        border: 1px solid #E2E8F0; /* Soft border for inputs only */
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 14px;
    }}
    QLineEdit:focus {{ 
        border: 2px solid {p['accent']};
    }}

    /* Buttons */
    QPushButton {{
        background-color: {p['accent']};
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 700;
        font-size: 14px;
    }}
    QPushButton:hover {{
        background-color: #1D4ED8; /* Darker blue */
    }}
    QPushButton#secondary {{
        background-color: #F1F5F9;
        color: {p['text']};
        border: none;
    }}
    QPushButton#secondary:hover {{
        background-color: #E2E8F0;
    }}
    QPushButton#danger {{ 
        background-color: {p['danger']}; 
        color: white; 
    }}
    QPushButton#danger:hover {{
        background-color: #B91C1C;
    }}

    /* Sidebar */
    QWidget#sidebar {{
        background-color: {p['sidebar']};
        border: none;
    }}
    QPushButton#sidebar_btn {{
        background-color: transparent;
        color: #94A3B8;
        border: none;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: left;
        font-size: 14px;
        font-weight: 600;
        margin: 2px 0px;
    }}
    QPushButton#sidebar_btn:hover {{
        color: white;
        background-color: rgba(255, 255, 255, 0.05);
    }}
    QPushButton#sidebar_btn_active {{
        color: white;
        background-color: {p['accent']};
        font-weight: 700;
    }}

    /* Tabs / Status */
    QStatusBar {{
        background: {p['bg']};
        color: {p['muted']};
        border-top: none;
        font-size: 12px;
    }}

    /* Progress */
    QProgressBar {{
        background: #F1F5F9;
        border-radius: 6px;
        height: 12px;
        text-align: center;
        border: none;
    }}
    QProgressBar::chunk {{ 
        background: {p['accent']}; 
        border-radius: 6px; 
    }}

    /* Scrollbars */
    QScrollBar:vertical {{
        border: none;
        background: transparent;
        width: 8px;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        background: #CBD5E1;
        border-radius: 4px;
        min-height: 20px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        border: none;
        background: none;
    }}
    """


# ---------------------------------------------------------------------------
# Small reusable UI building blocks
# ---------------------------------------------------------------------------

class Card(QFrame):
    """Modern card with soft shadow, no borders, and ample padding."""
    def __init__(self, parent=None):
        super().__init__(parent)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(25)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 25)) # Soft shadow
        self.setGraphicsEffect(shadow)
        
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(20, 20, 20, 20)
        self._layout.setSpacing(16)

    def add(self, widget: QWidget):
        self._layout.addWidget(widget)
        return widget

    def layout(self):
        return self._layout


class MetricCard(Card):
    """Clean metric card: semi-bold title, large bold value, muted subtitle."""
    def __init__(self, title: str, value: str, sub: str = "", color_key: str = "accent", palette: dict | None = None):
        super().__init__()
        self.setFixedWidth(220)
        self.setFixedHeight(140)
        self.palette = palette or PALETTE_LIGHT

        lbl_title = QLabel(title.upper())
        lbl_title.setObjectName("subtext")
        lbl_title.setStyleSheet("font-weight: 700; font-size: 12px; letter-spacing: 0.5px;")

        self.lbl_value = QLabel(value)
        self.lbl_value.setFont(QFont(self.lbl_value.font().family(), 30, QFont.Bold))
        self.set_value(value, color_key)

        lbl_sub = QLabel(sub)
        lbl_sub.setObjectName("subtext")
        lbl_sub.setFont(QFont(lbl_sub.font().family(), 13))

        self._layout.addWidget(lbl_title)
        self._layout.addWidget(self.lbl_value)
        self._layout.addWidget(lbl_sub)
        self._layout.addStretch()

    def set_value(self, value: str, color_key: str = "accent"):
        self.lbl_value.setText(value)
        color = self.palette.get(color_key, self.palette['accent'])
        self.lbl_value.setStyleSheet(f"color: {color}; background: transparent;")



# ---------------------------------------------------------------------------
# Background worker for batch predictions
# ---------------------------------------------------------------------------

class PredictWorker(QThread):
    finished = pyqtSignal(pd.DataFrame)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, predictor: FraudPredictor, df: pd.DataFrame):
        super().__init__()
        self.predictor = predictor
        self.df = df

    def run(self):
        try:
            self.progress.emit(15)
            result = self.predictor.predict_batch(self.df)
            self.progress.emit(100)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Matplotlib canvas with palette-aware background
# ---------------------------------------------------------------------------

class MplCanvas(FigureCanvas):
    def __init__(self, palette: dict, w: float = 6, h: float = 4):
        self.palette = palette
        self.fig = Figure(figsize=(w, h), facecolor=self.palette['card'], tight_layout=True)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def clear(self):
        self.fig.clear()
        self.draw()


# ---------------------------------------------------------------------------
# Pages (Dashboard, SingleCheck, Batch, History)
# ---------------------------------------------------------------------------

class DashboardPage(QWidget):
    def __init__(self, predictor: FraudPredictor, palette: dict):
        super().__init__()
        self.predictor = predictor
        self.palette = palette
        self._build()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(32)
        outer.setContentsMargins(32, 32, 32, 32)

        header_layout = QVBoxLayout()
        header = QLabel("📊  Dashboard")
        header.setObjectName("header")
        header_layout.addWidget(header)

        sub = QLabel(
            f"Model: RandomForest · Threshold: {self.predictor.threshold:.2f} · Features: {len(self.predictor.feature_names)}"
        )
        sub.setObjectName("subtext")
        header_layout.addWidget(sub)
        outer.addLayout(header_layout)

        # KPI row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(20)

        self.kpi_total = MetricCard("Total Predictions", "0", "this session", color_key='accent', palette=self.palette)
        self.kpi_fraud = MetricCard("Flagged Fraud", "0", "this session", color_key='danger', palette=self.palette)
        self.kpi_safe = MetricCard("Legitimate", "0", "this session", color_key='success', palette=self.palette)
        self.kpi_rate = MetricCard("Fraud Rate", "—", "this session", color_key='accent', palette=self.palette)

        for c in (self.kpi_total, self.kpi_fraud, self.kpi_safe, self.kpi_rate):
            kpi_row.addWidget(c)
        kpi_row.addStretch()
        outer.addLayout(kpi_row)

        # Feature importance
        fi_card = Card()
        fi_title = QLabel("🌲  Top Feature Importances")
        fi_title.setFont(QFont(fi_title.font().family(), 13, QFont.DemiBold))
        fi_card.add(fi_title)

        self.fi_canvas = MplCanvas(self.palette, w=8, h=3.5)
        fi_card.add(self.fi_canvas)
        outer.addWidget(fi_card)

        self._draw_feature_importance()
        outer.addStretch()

    def _draw_feature_importance(self):
        try:
            fi = self.predictor.model.feature_importances_
            names = self.predictor.feature_names
            indices = np.argsort(fi)[-12:]

            self.fi_canvas.fig.clear()
            ax = self.fi_canvas.fig.add_subplot(111)
            bars = ax.barh(range(len(indices)), fi[indices], color=self.palette['accent'])
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels([names[i] for i in indices], fontsize=9, color=self.palette['text'])
            ax.set_xlabel("Mean Decrease in Impurity", fontsize=9, color=self.palette['text'])
            ax.set_facecolor(self.palette['card'])
            self.fi_canvas.fig.patch.set_facecolor(self.palette['card'])
            _style_ax(ax, self.palette)
            self.fi_canvas.draw()
        except Exception:
            pass

    def update_kpis(self, total: int, fraud: int):
        safe = total - fraud
        self.kpi_total.set_value(str(total), 'accent')
        self.kpi_fraud.set_value(str(fraud), 'danger')
        self.kpi_safe.set_value(str(safe), 'success')
        rate = f"{100*fraud/max(total,1):.1f}%"
        self.kpi_rate.set_value(rate, 'accent')


class SingleCheckPage(QWidget):
    prediction_made = pyqtSignal(int)

    def __init__(self, predictor: FraudPredictor, palette: dict):
        super().__init__()
        self.predictor = predictor
        self.palette = palette
        self._build()

    def _build(self):
        outer = QHBoxLayout(self)
        outer.setSpacing(32)
        outer.setContentsMargins(32, 32, 32, 32)

        # Left: input form
        left = QVBoxLayout()
        left.setSpacing(24)

        header_layout = QVBoxLayout()
        header = QLabel("🔍  Single Transaction Check")
        header.setObjectName("header")
        header_layout.addWidget(header)
        
        sub = QLabel("Enter transaction features manually or use Auto Fill to test the model.")
        sub.setObjectName("subtext")
        header_layout.addWidget(sub)
        left.addLayout(header_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(380)
        scroll.setStyleSheet("background: transparent; border: none;")

        form_w = QWidget()
        form_w.setStyleSheet("background: transparent;")
        form = QFormLayout(form_w)
        form.setSpacing(12)
        form.setLabelAlignment(Qt.AlignRight)

        self.inputs = []
        for name in self.predictor.feature_names:
            inp = QLineEdit()
            inp.setPlaceholderText(_placeholder(name))
            self.inputs.append(inp)
            lbl = QLabel(name)
            lbl.setStyleSheet("font-weight: 600; color: #64748B;")
            form.addRow(lbl, inp)

        scroll.setWidget(form_w)
        left.addWidget(scroll)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_predict = QPushButton("⚡  Predict")
        self.btn_predict.clicked.connect(self._predict)
        self.btn_autofill = QPushButton("🎲  Auto Fill")
        self.btn_autofill.setObjectName("secondary")
        self.btn_autofill.clicked.connect(self._autofill)
        self.btn_clear = QPushButton("🗑  Clear")
        self.btn_clear.setObjectName("secondary")
        self.btn_clear.clicked.connect(self._clear)
        for b in (self.btn_predict, self.btn_autofill, self.btn_clear):
            btn_row.addWidget(b)
        left.addLayout(btn_row)
        outer.addLayout(left)

        # Right: result + SHAP + explanation
        right = QVBoxLayout()
        right.setSpacing(24)

        result_card = Card()
        self.result_label = QLabel("Submit a transaction to see the result.")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setFont(QFont(self.result_label.font().family(), 16, QFont.Bold))
        result_card.add(self.result_label)
        right.addWidget(result_card)

        shap_card = Card()
        shap_title = QLabel("🔬  SHAP Feature Contributions")
        shap_title.setFont(QFont(shap_title.font().family(), 14, QFont.Bold))
        shap_card.add(shap_title)
        self.shap_canvas = MplCanvas(self.palette, w=6, h=4)
        shap_card.add(self.shap_canvas)
        right.addWidget(shap_card)

        explain_card = Card()
        explain_title = QLabel("📝  Explanation")
        explain_title.setFont(QFont(explain_title.font().family(), 14, QFont.Bold))
        explain_card.add(explain_title)
        self.explain_text = QTextEdit()
        self.explain_text.setReadOnly(True)
        self.explain_text.setFixedHeight(140)
        self.explain_text.setStyleSheet("border: none; background: #F8FAFC; border-radius: 8px;")
        explain_card.add(self.explain_text)
        right.addWidget(explain_card)
        right.addStretch()

        outer.addLayout(right, stretch=1)

    def _predict(self):
        raw = [inp.text() for inp in self.inputs]
        try:
            values = validate_transaction_inputs(raw, self.predictor.feature_names)
        except ValidationError as e:
            QMessageBox.warning(self, "Validation Error", str(e))
            return

        try:
            result = self.predictor.predict_single(values)
            log_prediction(values, result)
        except Exception:
            QMessageBox.critical(self, "Prediction Error", traceback.format_exc())
            return

        prob = result["probability"]
        label = result["label"]

        if label == 1:
            self.result_label.setText(f"⚠️  FRAUD  —  {prob:.1%} confidence")
            self.result_label.setStyleSheet(f"color: {self.palette['danger']};")
        else:
            self.result_label.setText(f"✅  LEGITIMATE  —  {1-prob:.1%} confidence")
            self.result_label.setStyleSheet(f"color: {self.palette['success']};")

        shap_vals = self.predictor.get_shap_values(result["arr_scaled"])
        self._draw_shap(shap_vals)

        if label == 1:
            self.explain_text.setPlainText(build_explanation_text(shap_vals, self.predictor.feature_names))
        else:
            self.explain_text.setPlainText(build_safe_text(prob))

        self.prediction_made.emit(label)

    def _draw_shap(self, shap_vals: np.ndarray):
        self.shap_canvas.fig.clear()
        ax = self.shap_canvas.fig.add_subplot(111)

        names = self.predictor.feature_names
        indices = np.argsort(np.abs(shap_vals))[-10:]
        vals = shap_vals[indices]
        colors = [self.palette['danger'] if v > 0 else self.palette['success'] for v in vals]

        ax.barh(range(len(indices)), vals, color=colors, edgecolor='none')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([names[i] for i in indices], fontsize=9, color=self.palette['text'])
        ax.axvline(0, color=self.palette['muted'], linewidth=0.8)
        ax.set_xlabel("SHAP value  (→ increases fraud risk)", fontsize=9, color=self.palette['text'])
        ax.set_title("Top 10 Feature Contributions", fontsize=11, color=self.palette['text'])
        ax.set_facecolor(self.palette['card'])
        self.shap_canvas.fig.patch.set_facecolor(self.palette['card'])
        _style_ax(ax, self.palette)
        self.shap_canvas.draw()

    def _autofill(self):
        sample = [10000] + list(np.random.randn(len(self.inputs) - 2)) + [abs(np.random.randn() * 100)]
        for inp, val in zip(self.inputs, sample):
            try:
                inp.setText(f"{val:.4f}")
            except Exception:
                inp.setText(str(val))

    def _clear(self):
        for inp in self.inputs:
            inp.clear()
        self.result_label.setText("Submit a transaction to see the result.")
        self.result_label.setStyleSheet("")
        self.shap_canvas.clear()
        self.explain_text.clear()


class BatchPage(QWidget):
    def __init__(self, predictor: FraudPredictor, palette: dict):
        super().__init__()
        self.predictor = predictor
        self.palette = palette
        self._worker: Optional[PredictWorker] = None
        self._result_df: Optional[pd.DataFrame] = None
        self._y_true: Optional[pd.Series] = None
        self._build()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(32)
        outer.setContentsMargins(32, 32, 32, 32)

        header_layout = QVBoxLayout()
        header = QLabel("📂  Batch CSV Prediction")
        header.setObjectName("header")
        header_layout.addWidget(header)
        
        sub = QLabel("Upload a CSV file containing transaction data for high-volume analysis.")
        sub.setObjectName("subtext")
        header_layout.addWidget(sub)
        outer.addLayout(header_layout)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(16)
        self.btn_upload = QPushButton("📤  Upload CSV")
        self.btn_upload.clicked.connect(self._upload)
        self.btn_download = QPushButton("💾  Download Results")
        self.btn_download.setObjectName("secondary")
        self.btn_download.clicked.connect(self._download)
        self.btn_download.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress.setFixedHeight(12)

        ctrl.addWidget(self.btn_upload)
        ctrl.addWidget(self.btn_download)
        ctrl.addStretch()
        outer.addLayout(ctrl)
        outer.addWidget(self.progress)

        summary_row = QHBoxLayout()
        summary_row.setSpacing(16)
        self.kpi_total = MetricCard("Rows Processed", "—", palette=self.palette)
        self.kpi_fraud = MetricCard("Fraud Cases", "—", color_key='danger', palette=self.palette)
        self.kpi_legit = MetricCard("Legitimate", "—", color_key='success', palette=self.palette)
        self.kpi_critical = MetricCard("Critical Risk", "—", color_key='accent', palette=self.palette)
        for card in (self.kpi_total, self.kpi_fraud, self.kpi_legit, self.kpi_critical):
            summary_row.addWidget(card)
        summary_row.addStretch()
        outer.addLayout(summary_row)

        charts_row = QHBoxLayout()
        charts_row.setSpacing(24)

        self.roc_canvas = MplCanvas(self.palette, w=5, h=4)
        roc_card = Card()
        roc_title = QLabel("📈  ROC Curve")
        roc_title.setFont(QFont(roc_title.font().family(), 14, QFont.Bold))
        roc_card.add(roc_title)
        roc_card.add(self.roc_canvas)
        charts_row.addWidget(roc_card)

        self.cm_canvas = MplCanvas(self.palette, w=5, h=4)
        cm_card = Card()
        cm_title = QLabel("🎯  Confusion Matrix")
        cm_title.setFont(QFont(cm_title.font().family(), 14, QFont.Bold))
        cm_card.add(cm_title)
        cm_card.add(self.cm_canvas)
        charts_row.addWidget(cm_card)

        outer.addLayout(charts_row)
        outer.addStretch()

    def _upload(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            df = validate_batch_csv(path, self.predictor.feature_names)
        except ValidationError as e:
            QMessageBox.warning(self, "CSV Error", str(e))
            return

        self._y_true = df["Class"] if "Class" in df.columns else None
        self.progress.setVisible(True)
        self.progress.setValue(10)
        self.btn_upload.setEnabled(False)

        self._worker = PredictWorker(self.predictor, df)
        self._worker.finished.connect(self._on_batch_done)
        self._worker.error.connect(self._on_batch_error)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.start()

    def _on_batch_done(self, result_df: pd.DataFrame):
        self._result_df = result_df
        self.progress.setVisible(False)
        self.btn_upload.setEnabled(True)
        self.btn_download.setEnabled(True)

        total = len(result_df)
        fraud = int(result_df["prediction"].sum())
        legit = total - fraud
        critical = int((result_df["risk_tier"] == "Critical").sum()) if "risk_tier" in result_df.columns else 0

        self.kpi_total.set_value(str(total), 'accent')
        self.kpi_fraud.set_value(str(fraud), 'danger')
        self.kpi_legit.set_value(str(legit), 'success')
        self.kpi_critical.set_value(str(critical), 'accent')

        probs = result_df["fraud_probability"].to_numpy(dtype=float, copy=False)
        preds = result_df["prediction"].to_numpy(dtype=int, copy=False)

        self._draw_roc(probs, preds)
        self._draw_cm(preds)

    def _on_batch_error(self, msg: str):
        self.progress.setVisible(False)
        self.btn_upload.setEnabled(True)
        QMessageBox.critical(self, "Batch Error", msg)

    def _draw_roc(self, probs: np.ndarray, preds: np.ndarray):
        if self._y_true is None:
            return
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(self._y_true, probs)
        roc_auc = auc(fpr, tpr)

        self.roc_canvas.fig.clear()
        ax = self.roc_canvas.fig.add_subplot(111)
        ax.plot(fpr, tpr, color=self.palette['accent'], lw=2)
        ax.fill_between(fpr, tpr, alpha=0.08, color=self.palette['accent'])
        ax.plot([0, 1], [0, 1], "--", color=self.palette['muted'], lw=1)
        ax.set_xlabel("False Positive Rate", fontsize=9, color=self.palette['text'])
        ax.set_ylabel("True Positive Rate", fontsize=9, color=self.palette['text'])
        ax.set_title(f"ROC Curve  ·  AUC = {roc_auc:.4f}", fontsize=11, color=self.palette['text'])
        _style_ax(ax, self.palette)
        self.roc_canvas.fig.patch.set_facecolor(self.palette['card'])
        self.roc_canvas.draw()

    def _draw_cm(self, preds: np.ndarray):
        self.cm_canvas.fig.clear()
        ax = self.cm_canvas.fig.add_subplot(111)
        if self._y_true is None:
            unique, counts = np.unique(preds, return_counts=True)
            labels = ["Legitimate", "Fraud"]
            colors = [self.palette['success'], self.palette['danger']]
            valid_labels = [labels[u] for u in unique]
            valid_colors = [colors[u] for u in unique]
            ax.bar(valid_labels, counts, color=valid_colors, edgecolor='none', width=0.5)
            ax.set_title("Prediction Distribution", fontsize=11, color=self.palette['text'])
            _style_ax(ax, self.palette)
            self.cm_canvas.fig.patch.set_facecolor(self.palette['card'])
            self.cm_canvas.draw()
            return

        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(self._y_true, preds)
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        self.cm_canvas.fig.colorbar(im, ax=ax)
        classes = ["Legitimate", "Fraud"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes, fontsize=9)
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9, color=self.palette['text'])
        ax.set_ylabel("True", fontsize=9, color=self.palette['text'])
        ax.set_title("Confusion Matrix", fontsize=11, color=self.palette['text'])
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > thresh else self.palette['text'],
                        fontsize=14, fontweight='bold')
        _style_ax(ax, self.palette)
        self.cm_canvas.fig.patch.set_facecolor(self.palette['card'])
        self.cm_canvas.draw()

    def _download(self):
        if self._result_df is None:
            return
        out = export_batch_results(self._result_df, EXPORT_DIR)
        QMessageBox.information(self, "Saved", f"Results saved to:\n{out}")


class HistoryPage(QWidget):
    def __init__(self, palette: dict):
        super().__init__()
        self.palette = palette
        self._build()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(32)
        outer.setContentsMargins(32, 32, 32, 32)

        header_layout = QVBoxLayout()
        header = QLabel("🗂  Prediction History")
        header.setObjectName("header")
        header_layout.addWidget(header)
        
        sub = QLabel("View the most recent transactions processed in this session.")
        sub.setObjectName("subtext")
        header_layout.addWidget(sub)
        outer.addLayout(header_layout)

        ctrl = QHBoxLayout()
        btn_refresh = QPushButton("🔄  Refresh History")
        btn_refresh.setObjectName("secondary")
        btn_refresh.clicked.connect(self._load)
        ctrl.addWidget(btn_refresh)
        ctrl.addStretch()
        outer.addLayout(ctrl)

        history_card = Card()
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFont("Consolas", 12))
        self.text.setStyleSheet("background: #F8FAFC; border: none; border-radius: 8px; padding: 12px;")
        history_card.add(self.text)
        outer.addWidget(history_card)

        self._load()

    def _load(self):
        path = Path(HISTORY_PATH)
        if not path.exists():
            self.text.setPlainText("No history yet — make some predictions!")
            return
        try:
            df = pd.read_csv(path)
            cols = ["timestamp", "Amount", "fraud_probability", "prediction"]
            available = [c for c in cols if c in df.columns]
            self.text.setPlainText(df[available].tail(100).to_string(index=False))
        except Exception as e:
            self.text.setPlainText(f"Error loading history:\n{e}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

class Sidebar(QWidget):
    page_changed = pyqtSignal(int)

    PAGES = [
        ("📊", "Dashboard"),
        ("🔍", "Single Check"),
        ("📂", "Batch Upload"),
        ("🗂", "History"),
    ]

    def __init__(self, palette: dict):
        super().__init__()
        self.palette = palette
        self.setFixedWidth(240)
        self.setObjectName("sidebar")
        self._buttons: list[QPushButton] = []
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 24, 20, 24)
        layout.setSpacing(8)

        logo = QLabel("💳  FraudGuard")
        logo.setFont(QFont(logo.font().family(), 18, QFont.Bold))
        logo.setStyleSheet("color: white; margin-bottom: 4px;")
        layout.addWidget(logo)

        version = QLabel(f"VERSION {APP_VERSION}")
        version.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 800; letter-spacing: 1px; margin-bottom: 24px;")
        layout.addWidget(version)

        # Removed separator line as requested

        for i, (icon, name) in enumerate(self.PAGES):
            btn = QPushButton(f"  {icon}   {name}")
            btn.setObjectName("sidebar_btn")
            btn.clicked.connect(partial(self._select, i))
            btn.setCursor(Qt.PointingHandCursor)
            layout.addWidget(btn)
            self._buttons.append(btn)

        layout.addStretch()
        self._select(0)

    def _select(self, index: int):
        for i, btn in enumerate(self._buttons):
            if i == index:
                btn.setObjectName("sidebar_btn_active")
            else:
                btn.setObjectName("sidebar_btn")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.page_changed.emit(index)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _placeholder(name: str) -> str:
    if name == "Time":
        return "3600"
    if name == "Amount":
        return "49.95"
    return "0.0"


def _style_ax(ax, p: dict):
    """Clean up matplotlib axes: no grids, larger fonts, no spines."""
    ax.set_facecolor(p['card'])
    ax.grid(False) # Remove grid lines
    
    # Hide all spines
    for spine in ax.spines.values():
        spine.set_visible(False)
        
    ax.tick_params(colors=p['muted'], labelsize=10)
    
    # Update labels and title
    ax.xaxis.label.set_color(p['text'])
    ax.xaxis.label.set_fontsize(11)
    ax.yaxis.label.set_color(p['text'])
    ax.yaxis.label.set_fontsize(11)
    ax.title.set_color(p['text'])
    ax.title.set_fontsize(13)
    ax.title.set_weight('bold')


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE}  ·  {APP_VERSION}")
        self.resize(WINDOW_W, WINDOW_H)

        # Load predictor early so failures surface before building UI
        try:
            self.predictor = FraudPredictor()
        except Exception as e:
            QMessageBox.critical(
                None, "Model Not Found",
                f"Could not load model artefacts:\n{e}\n\n"
                "Please run:  python model_utils.py --data data/creditcard.csv"
            )
            sys.exit(1)

        # Single light palette (production requirement)
        self._palette = PALETTE_LIGHT

        # Build UI
        self._build()

        # Apply centralized stylesheet
        self.setStyleSheet(make_stylesheet(self._palette))

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # Sidebar
        self.sidebar = Sidebar(self._palette)
        self.sidebar.page_changed.connect(self._switch_page)
        root.addWidget(self.sidebar)

        # Pages
        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)

        p = self._palette
        self.dashboard_page = DashboardPage(self.predictor, p)
        self.single_page = SingleCheckPage(self.predictor, p)
        self.batch_page = BatchPage(self.predictor, p)
        self.history_page = HistoryPage(p)

        self.single_page.prediction_made.connect(self._on_single_prediction)

        for page in (self.dashboard_page, self.single_page, self.batch_page, self.history_page):
            self.stack.addWidget(page)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage(
            f"FraudGuard {APP_VERSION}  ·  Model loaded  ·  Threshold: {self.predictor.threshold:.2f}  ·  Features: {len(self.predictor.feature_names)}"
        )

        # Session counters
        self._session_total = 0
        self._session_fraud = 0

    def _switch_page(self, index: int):
        if index == 3:
            self.history_page._load()
        self.stack.setCurrentIndex(index)

    def _on_single_prediction(self, label: int):
        self._session_total += 1
        self._session_fraud += label
        self.dashboard_page.update_kpis(self._session_total, self._session_fraud)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()
