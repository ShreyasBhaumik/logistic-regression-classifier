import numpy as np


def _validate(y_true, y_pred):
    a, b = np.asarray(y_true), np.asarray(y_pred)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Inputs must be 1D arrays with equal lengths")
    if not np.all(np.isin(a, [0, 1])) or not np.all(np.isin(b, [0, 1])):
        raise ValueError("Labels must be binary (0 and 1)")
    return a.astype(int), b.astype(int)


def confusion_matrix(y_true, y_pred):
    a, b = _validate(y_true, y_pred)
    return np.array([
        [np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))],
        [np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))]
    ], dtype=int)


def accuracy_score(y_true, y_pred):
    a, b = _validate(y_true, y_pred)
    if len(a) == 0:
        raise ValueError("Cannot score empty arrays")
    return float(np.mean(a == b))


def precision_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(tp / (tp + fp)) if tp + fp else 0.0


def recall_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(tp / (tp + fn)) if tp + fn else 0.0


def f1_score(y_true, y_pred):
    p, r = precision_score(y_true, y_pred), recall_score(y_true, y_pred)
    return float(2 * p * r / (p + r)) if p + r else 0.0
