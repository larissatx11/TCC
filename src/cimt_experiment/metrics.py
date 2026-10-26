from __future__ import annotations

from typing import Iterable

import numpy as np

def classification_metrics(
    labels: Iterable[int], probabilities: Iterable[float], threshold: float = 0.5
) -> dict[str, float]:
    """Calcula todas as métricas da proposta a partir da probabilidade positiva."""
    labels_array = np.asarray(list(labels), dtype=int)
    probability_array = np.asarray(list(probabilities), dtype=float)
    predictions = (probability_array >= threshold).astype(int)
    tn = int(np.sum((labels_array == 0) & (predictions == 0)))
    fp = int(np.sum((labels_array == 0) & (predictions == 1)))
    fn = int(np.sum((labels_array == 1) & (predictions == 0)))
    tp = int(np.sum((labels_array == 1) & (predictions == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    auc = _binary_auc(labels_array, probability_array)
    return {
        "accuracy": float(np.mean(labels_array == predictions)),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1_score": float(f1),
        "auc_roc": float(auc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

def _binary_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """AUC pelo método dos postos, incluindo tratamento correto de empates."""
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    ranks = np.arange(1, len(labels) + 1, dtype=float)
    start = 0
    while start < len(ranks):
        end = start + 1
        while end < len(ranks) and sorted_probabilities[end] == sorted_probabilities[start]:
            end += 1
        ranks[start:end] = ranks[start:end].mean()
        start = end
    rank_sum = float(ranks[labels[order] == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)