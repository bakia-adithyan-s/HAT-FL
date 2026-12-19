"""Clean classification evaluation metrics and server-side validation for HAT-FL."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from flwr.app import MetricRecord
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from hatfl.models.model_utils import predict_and_evaluate


def _resolve_class_names(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] | None,
) -> list[str]:
    if class_names is not None:
        return [str(c) for c in class_names]
    max_label = max(max(y_true), max(y_pred))
    return [str(i) for i in range(max_label + 1)]


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    loss: float,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute global, macro/weighted, per-class metrics and confusion matrix."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute classification metrics on empty predictions.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred)})."
        )

    resolved_classes = _resolve_class_names(y_true, y_pred, class_names)
    labels = list(range(len(resolved_classes)))
    acc = float(accuracy_score(y_true, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(resolved_classes):
        per_class[cls_name] = {
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1": float(per_f1[idx]),
            "support": int(per_support[idx]),
        }

    return {
        "loss": float(loss),
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "num_samples": len(y_true),
        "class_order": resolved_classes,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def to_flower_metric_record(metrics: dict[str, Any]) -> MetricRecord:
    """Convert scalar evaluation summary metrics into a Flower MetricRecord."""
    return MetricRecord(
        {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "macro_precision": float(metrics["macro_precision"]),
            "macro_recall": float(metrics["macro_recall"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "num_samples": int(metrics["num_samples"]),
        }
    )


def evaluate_global_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a PyTorch model on a held-out dataloader and compute full metrics."""
    avg_loss, y_true, y_pred = predict_and_evaluate(
        model=model, dataloader=dataloader, device=device
    )
    return compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        loss=avg_loss,
        class_names=class_names,
    )
