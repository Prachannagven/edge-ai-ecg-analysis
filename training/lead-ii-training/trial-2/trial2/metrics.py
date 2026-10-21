from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, auc, f1_score, roc_auc_score, roc_curve


def constrained_operating_point(target: np.ndarray, score: np.ndarray, max_fpr: float) -> dict[str, float]:
    """Return maximum TPR attainable without exceeding max_fpr.

    Ties in TPR are resolved by higher threshold, which is the more conservative
    operating point. The returned threshold is determined from this partition.
    """
    fpr, tpr, thresholds = roc_curve(target, score)
    eligible = np.flatnonzero(fpr <= max_fpr + 1e-12)
    best_tpr = np.max(tpr[eligible])
    tied = eligible[np.isclose(tpr[eligible], best_tpr, rtol=0, atol=1e-12)]
    index = tied[np.argmax(thresholds[tied])]
    return {"threshold": float(thresholds[index]), "tpr": float(tpr[index]), "fpr": float(fpr[index])}


def binary_at_threshold(target: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = score >= threshold
    truth = target.astype(bool)
    tp = int(np.sum(prediction & truth)); fn = int(np.sum(~prediction & truth))
    tn = int(np.sum(~prediction & ~truth)); fp = int(np.sum(prediction & ~truth))
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(target),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": float(f1_score(target, prediction, zero_division=0)),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def score_metrics(type_target: np.ndarray, type_score: np.ndarray, any_target: np.ndarray, any_score: np.ndarray, max_fpr: float) -> dict:
    type_prediction = type_score >= 0.5
    aps = [average_precision_score(type_target[:, i], type_score[:, i]) for i in range(type_target.shape[1]) if np.unique(type_target[:, i]).size == 2]
    point = constrained_operating_point(any_target, any_score, max_fpr)
    fpr, tpr, _ = roc_curve(any_target, any_score)
    stop = np.searchsorted(fpr, max_fpr, side="right")
    partial_fpr = np.r_[fpr[:stop], max_fpr]
    partial_tpr = np.r_[tpr[:stop], np.interp(max_fpr, fpr, tpr)]
    return {
        "type_label_accuracy": float(np.mean(type_prediction == type_target.astype(bool))),
        "type_exact_accuracy": float(np.mean(np.all(type_prediction == type_target.astype(bool), axis=1))),
        "type_macro_ap": float(np.mean(aps)),
        "binary_auroc": float(roc_auc_score(any_target, any_score)),
        "binary_ap": float(average_precision_score(any_target, any_score)),
        "binary_partial_auc_0_to_max_fpr": float(auc(partial_fpr, partial_tpr)),
        "operating_point": point,
        "at_0_5": binary_at_threshold(any_target, any_score, 0.5),
    }
