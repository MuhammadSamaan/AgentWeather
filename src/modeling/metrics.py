"""Evaluation metrics for the regression targets and the rain classifier."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.modeling.baseline import circular_diff


def regression_metrics(actual, pred, circular=False):
    """Return RMSE, MAE and R2 (R2 is NaN for angles)."""
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    if circular:
        err = circular_diff(pred, actual)
        r2 = np.nan
    else:
        err = pred - actual
        r2 = 1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
    return {"RMSE": np.sqrt((err ** 2).mean()), "MAE": np.abs(err).mean(), "R2": r2}


def best_f1_threshold(y_true, prob):
    """Probability threshold that maximises F1 (used to turn probabilities into yes/no)."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred = prob >= thr
        tp = np.sum(pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        fn = np.sum(~pred & (y_true == 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1
    return best_thr


def classification_metrics(y_true, prob, threshold):
    """Probability quality (PR-AUC, ROC-AUC, Brier) and precision/recall at `threshold`."""
    y_true = np.asarray(y_true, dtype=int)
    pred = prob >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    return {
        "PR_AUC": average_precision_score(y_true, prob),
        "ROC_AUC": roc_auc_score(y_true, prob),
        "Brier": brier_score_loss(y_true, prob),
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
    }