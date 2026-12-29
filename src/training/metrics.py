from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def _binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = y_prob >= threshold

    auc = float(roc_auc_score(y_true, y_prob)) if np.unique(y_true).size == 2 else float('nan')
    return {
        'acc': float(accuracy_score(y_true, y_pred)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'auc': auc,
    }


def aggregate_clip_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clip_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Average window probabilities per clip_id."""
    probs_by_clip: dict[str, list[float]] = defaultdict(list)
    label_by_clip: dict[str, float] = {}
    for cid, label, prob in zip(clip_ids, y_true, y_prob, strict=True):
        probs_by_clip[cid].append(float(prob))
        label_by_clip[cid] = float(label)

    clip_y = np.array([label_by_clip[c] for c in probs_by_clip], dtype=np.float32)
    clip_p = np.array([np.mean(probs_by_clip[c]) for c in probs_by_clip], dtype=np.float32)
    return clip_y, clip_p


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Grid-search probability threshold in [0.1, 0.9] maximizing F1 score."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.1, 0.9, 81):
        score = float(f1_score(y_true, (y_prob >= thr), zero_division=0))
        if score > best_f1:
            best_f1, best_thr = score, float(thr)
    return round(best_thr, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clip_ids: list[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute window-level and (optionally) clip-level binary classification metrics."""
    window_scores = _binary_metrics(y_true, y_prob, threshold=threshold)
    metrics = {f'window_{k}': v for k, v in window_scores.items()}

    if clip_ids is not None:
        clip_y, clip_p = aggregate_clip_predictions(y_true, y_prob, clip_ids)
        clip_scores = _binary_metrics(clip_y, clip_p, threshold=threshold)
        metrics.update({f'clip_{k}': v for k, v in clip_scores.items()})

    return metrics
