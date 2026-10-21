from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _safe_score(function, target: np.ndarray, score: np.ndarray) -> float:
    if np.unique(target).size < 2:
        return float("nan")
    return float(function(target, score))


def calculate_metrics(type_target: np.ndarray, type_score: np.ndarray, any_target: np.ndarray, any_score: np.ndarray) -> dict[str, float]:
    type_prediction = type_score >= 0.5
    type_boolean = type_target.astype(bool)
    type_aps = [
        average_precision_score(type_target[:, index], type_score[:, index])
        for index in range(type_target.shape[1])
        if np.unique(type_target[:, index]).size == 2
    ]
    any_prediction = any_score >= 0.5
    any_boolean = any_target.astype(bool)
    tp = int(np.sum(any_prediction & any_boolean))
    tn = int(np.sum(~any_prediction & ~any_boolean))
    fp = int(np.sum(any_prediction & ~any_boolean))
    fn = int(np.sum(~any_prediction & any_boolean))
    return {
        "type_label_accuracy": float(np.mean(type_prediction == type_boolean)),
        "type_exact_accuracy": float(np.mean(np.all(type_prediction == type_boolean, axis=1))),
        "type_macro_ap": float(np.mean(type_aps)) if type_aps else float("nan"),
        "any_accuracy": float(np.mean(any_prediction == any_boolean)),
        "any_sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "any_specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "any_f1": float(f1_score(any_target, any_prediction, zero_division=0)),
        "any_auroc": _safe_score(roc_auc_score, any_target, any_score),
        "any_ap": _safe_score(average_precision_score, any_target, any_score),
    }
