"""Test metrics. The tables use the first metric of each kind of task."""
from __future__ import annotations

import numpy as np

METRICS = {"regression": ("R2", "MAE", "RMSE"), "classification": ("F1_macro", "precision_macro", "recall_macro", "accuracy"), "distribution": ("L1", "KL", "Chebyshev")}
METRIC = {kind: names[0] for kind, names in METRICS.items()}
OTHERS = [m for names in METRICS.values() for m in names[1:]]
HIGHER_IS_BETTER = {"r": True} | {m: m not in ("MAE", "RMSE", "L1", "KL", "Chebyshev") for names in METRICS.values() for m in names}


def score(kind: str, y: np.ndarray, out: np.ndarray) -> dict[str, float]:
    return {"regression": regression, "classification": classification, "distribution": distribution}[kind](y, out)


def regression(y, out):
    """R2, and errors in units of the standard deviation of the training targets."""
    y, p = np.asarray(y, np.float64).reshape(-1), np.asarray(out, np.float64).reshape(-1)
    mse = float(np.mean((y - p) ** 2))
    return {"R2": 1.0 - mse / float(np.var(y)), "MAE": float(np.mean(np.abs(y - p))), "RMSE": mse**0.5}


def pearson(y, out) -> float:
    """Correlation, 0 if the prediction is constant (used for the transfer between cities)."""
    y, p = np.asarray(y, np.float64).reshape(-1), np.asarray(out, np.float64).reshape(-1)
    y, p = y - y.mean(), p - p.mean()
    size = np.sqrt(np.sum(y * y) * np.sum(p * p))
    return float(np.sum(y * p) / size) if size > 0 else 0.0


def classification(y, out):
    """Macro F1, precision, recall and the accuracy. Averages run over the classes that occur in the test labels."""
    y, p = np.asarray(y).reshape(-1), np.asarray(out).argmax(1)
    classes = np.unique(y)
    hit = np.array([np.sum((y == c) & (p == c)) for c in classes], np.float64)
    true, predicted = np.array([np.sum(y == c) for c in classes]), np.array([np.sum(p == c) for c in classes])
    precision = np.divide(hit, predicted, out=np.zeros_like(hit), where=predicted > 0)
    recall = hit / true
    return {"F1_macro": float(np.mean(2 * hit / (true + predicted))), "precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()), "accuracy": float(np.mean(y == p))}


def distribution(y, out):
    """L1 distance, KL divergence and Chebyshev distance between the observed shares and the softmax of the outputs, averaged over units."""
    z = np.asarray(out, np.float64)
    q = np.exp(z - z.max(1, keepdims=True))
    p, q = np.clip(np.asarray(y, np.float64), 1e-12, 1), np.clip(q / q.sum(1, keepdims=True), 1e-12, 1)
    p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
    return {"L1": float(np.mean(np.abs(p - q).sum(1))), "KL": float(np.mean(np.sum(p * (np.log(p) - np.log(q)), 1))), "Chebyshev": float(np.mean(np.abs(p - q).max(1)))}


def reference_score(kind: str, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    """Score of a prediction without any embedding: the training mean, the most frequent training class or the mean training shares."""
    if kind == "regression":
        return regression(y[test], np.full(len(test), np.mean(np.asarray(y[train], np.float64))))["R2"]
    if kind == "classification":
        return classification(y[test], np.tile(np.bincount(y[train], minlength=int(y.max()) + 1), (len(test), 1)))["F1_macro"]
    return distribution(y[test], np.log(np.clip(np.mean(np.asarray(y[train], np.float64), 0), 1e-12, 1))[None].repeat(len(test), 0))["L1"]
