"""Dataset-aware primary metrics (ROC-AUC for imbalanced binary graphs) and validation tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from core.protocol import DATASET_REGISTRY


def compute_task_metrics(
    dataset_name: str,
    logits: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """Compute canonical primary metric plus secondary diagnostics for a registered dataset."""
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset '{dataset_name}'")
    spec = DATASET_REGISTRY[dataset_name]

    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if logits_arr.ndim != 2 or logits_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError(
            f"Shape mismatch: logits {logits_arr.shape} vs labels {labels_arr.shape}"
        )
    if logits_arr.shape[1] != spec.num_classes:
        raise ValueError(
            f"{dataset_name} expects {spec.num_classes} logits columns, got {logits_arr.shape[1]}"
        )

    preds = logits_arr.argmax(axis=1)
    acc = float(accuracy_score(labels_arr, preds))
    macro_f1 = float(f1_score(labels_arr, preds, average="macro", zero_division=0))

    if spec.primary_metric == "roc_auc":
        unique_cls = np.unique(labels_arr)
        if len(unique_cls) < 2:
            raise ValueError(
                f"Cannot compute ROC-AUC for {dataset_name}: only class {unique_cls.tolist()} present."
            )
        margin = logits_arr[:, 1] - logits_arr[:, 0]
        auc = float(roc_auc_score(labels_arr, margin))
        return {
            "metric_name": "roc_auc",
            "primary_metric": auc,
            "roc_auc": auc,
            "accuracy": acc,
            "macro_f1": macro_f1,
        }

    return {
        "metric_name": "accuracy",
        "primary_metric": acc,
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


@dataclass
class _TrackedBest:
    step: int
    val_score: float
    payload: Any


class BestValTracker:
    """Enforces validation-based checkpoint selection before reporting test performance."""

    def __init__(self, higher_is_better: bool = True) -> None:
        self.higher_is_better = higher_is_better
        self._best: Optional[_TrackedBest] = None

    def update(self, step: int, val_score: float, payload: Any) -> bool:
        """Record a validation checkpoint; returns True if it becomes the new best."""
        val_f = float(val_score)
        if not math.isfinite(val_f):
            raise ValueError(f"Non-finite validation score {val_score!r} at step {step}")
        if self._best is None:
            self._best = _TrackedBest(step=step, val_score=val_f, payload=payload)
            return True
        improved = (val_f > self._best.val_score) if self.higher_is_better else (val_f < self._best.val_score)
        if improved:
            self._best = _TrackedBest(step=step, val_score=val_f, payload=payload)
            return True
        return False

    def finalize(self) -> _TrackedBest:
        """Return best validated checkpoint or fail if validation was never run."""
        if self._best is None:
            raise RuntimeError(
                "BestValTracker.finalize() called before any validation update(). "
                "Reporting unvalidated last-epoch test metrics is forbidden."
            )
        return self._best
