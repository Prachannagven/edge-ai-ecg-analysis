from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def minimum_fpr_at_tpr(target: np.ndarray, score: np.ndarray, required_tpr: float) -> dict[str, float | int]:
    """Return the most conservative minimum-FPR ROC point meeting required_tpr."""
    fpr, tpr, thresholds = roc_curve(target, score)
    eligible = np.flatnonzero(tpr >= required_tpr)
    minimum_fpr = np.min(fpr[eligible])
    tied = eligible[np.isclose(fpr[eligible], minimum_fpr, rtol=0, atol=1e-12)]
    index = tied[np.argmax(thresholds[tied])]
    prediction = score >= thresholds[index]
    truth = target.astype(bool)
    return {
        "required_tpr": float(required_tpr),
        "threshold": float(thresholds[index]),
        "tpr": float(tpr[index]),
        "fpr": float(fpr[index]),
        "tp": int(np.sum(prediction & truth)),
        "fn": int(np.sum(~prediction & truth)),
        "fp": int(np.sum(prediction & ~truth)),
        "tn": int(np.sum(~prediction & ~truth)),
    }


def binary_at_threshold(target: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float | int]:
    prediction = score >= threshold
    truth = target.astype(bool)
    tp = int(np.sum(prediction & truth)); fn = int(np.sum(~prediction & truth))
    tn = int(np.sum(~prediction & ~truth)); fp = int(np.sum(prediction & ~truth))
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(target),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "fpr": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def score_metrics(type_target: np.ndarray, type_score: np.ndarray, any_target: np.ndarray, any_score: np.ndarray, required_tprs: list[float]) -> dict:
    return {
        "type_label_accuracy": float(np.mean((type_score >= 0.5) == type_target)),
        "type_exact_accuracy": float(np.mean(np.all((type_score >= 0.5) == type_target, axis=1))),
        "type_macro_ap": float(np.mean([average_precision_score(type_target[:, i], type_score[:, i]) for i in range(type_target.shape[1])])),
        "binary_auroc": float(roc_auc_score(any_target, any_score)),
        "binary_ap": float(average_precision_score(any_target, any_score)),
        "at_0_5": binary_at_threshold(any_target, any_score, 0.5),
        "required_tpr_points": {
            f"{required:.2f}": minimum_fpr_at_tpr(any_target, any_score, required)
            for required in required_tprs
        },
    }
