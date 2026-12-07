from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def _binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    y_int = y_true.astype(np.int32)

    auc = float(roc_auc_score(y_int, y_prob)) if np.unique(y_int).size == 2 else float('nan')
    return {
        'acc': float(accuracy_score(y_int, y_pred)),
        'f1': float(f1_score(y_int, y_pred, zero_division=0)),
        'precision': float(precision_score(y_int, y_pred, zero_division=0)),
        'recall': float(recall_score(y_int, y_pred, zero_division=0)),
        'auc': auc,
    }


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
        probs_by_clip: dict[str, list[float]] = defaultdict(list)
        label_by_clip: dict[str, float] = {}
        for cid, label, prob in zip(clip_ids, y_true, y_prob, strict=True):
            probs_by_clip[cid].append(float(prob))
            label_by_clip[cid] = float(label)

        clip_y = np.array([label_by_clip[c] for c in probs_by_clip], dtype=np.float32)
        clip_p = np.array([np.mean(probs_by_clip[c]) for c in probs_by_clip], dtype=np.float32)
        clip_scores = _binary_metrics(clip_y, clip_p, threshold=threshold)
        metrics.update({f'clip_{k}': v for k, v in clip_scores.items()})

    return metrics
