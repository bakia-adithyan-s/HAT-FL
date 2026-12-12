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

from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.models.model_utils import predict_and_evaluate


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    loss: float,
    class_names: Sequence[str] = HAM10000_CLASSES,
) -> dict[str, Any]:
    """Compute global, macro/weighted, per-class metrics and confusion matrix."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute classification metrics on empty predictions.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred)})."
        )

    labels = list(range(len(class_names)))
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
    for idx, cls_name in enumerate(class_names):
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
        "class_order": list(class_names),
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
    class_names: Sequence[str] = HAM10000_CLASSES,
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
