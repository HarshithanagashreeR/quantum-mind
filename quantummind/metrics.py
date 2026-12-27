import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def expected_calibration_error(y, p, bins=10):
    """Binary ECE using the confidence of the predicted class."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y, p):
    pred = (p >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro"),
        "ece": expected_calibration_error(y, p),
    }
    out["auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return {k: float(v) for k, v in out.items()}
