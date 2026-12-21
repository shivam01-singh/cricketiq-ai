"""Metric helpers (all computed on real hold-out predictions - nothing is hard-coded)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)

from .config import TRAIN_FRAC, VAL_FRAC


def chrono_split(n: int, train=TRAIN_FRAC, val=VAL_FRAC):
    """Chronological split indices (data must already be sorted by time)."""
    a, b = int(n * train), int(n * (train + val))
    return slice(0, a), slice(a, b), slice(b, n)


def binary_metrics(y, proba, thr: float = 0.5) -> dict:
    y = np.asarray(y)
    proba = np.asarray(proba)
    pred = (proba >= thr).astype(int)
    two = len(np.unique(y)) > 1
    fpr, tpr, _ = roc_curve(y, proba) if two else (np.array([0, 1]), np.array([0, 1]), None)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)) if two else float("nan"),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "brier": float(brier_score_loss(y, proba)),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "fpr": fpr.tolist(), "tpr": tpr.tolist(), "n": int(len(y)),
    }


def regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)), "n": int(len(y))}


def multiclass_metrics(y, pred, labels) -> dict:
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "confusion": confusion_matrix(y, pred, labels=labels).tolist(), "n": int(len(y))}
