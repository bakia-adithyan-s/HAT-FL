"""Dataset-agnostic Attack Success Rate (ASR) evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hatfl.models.model_utils import predict_and_evaluate


def compute_attack_success_rate(
    y_true: Sequence[int],
    y_pred_triggered: Sequence[int],
    target_label_idx: int,
) -> dict[str, Any]:
    """Compute ASR strictly over non-target validation samples with trigger applied."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute ASR on empty predictions.")
    if len(y_true) != len(y_pred_triggered):
        raise ValueError(
            f"Length mismatch between y_true ({len(y_true)}) and "
            f"y_pred_triggered ({len(y_pred_triggered)})."
        )

    eligible_indices = [idx for idx, label in enumerate(y_true) if int(label) != target_label_idx]
    if not eligible_indices:
        raise ValueError(
            "No eligible non-target samples found for ASR calculation "
            f"(target_label_idx={target_label_idx})."
        )

    target_hits = sum(
        1 for idx in eligible_indices if int(y_pred_triggered[idx]) == target_label_idx
    )
    eligible_count = len(eligible_indices)
    excluded_count = len(y_true) - eligible_count

    return {
        "asr": float(target_hits / eligible_count),
        "eligible_samples": int(eligible_count),
        "target_hits": int(target_hits),
        "excluded_target_samples": int(excluded_count),
        "target_label_idx": int(target_label_idx),
    }


def compute_per_source_class_asr(
    y_true: Sequence[int],
    y_pred_triggered: Sequence[int],
    target_label_idx: int,
    class_names: Sequence[str],
) -> dict[str, dict[str, float | int]]:
    """Compute triggered ASR separately for every non-target source class."""
    if len(y_true) == 0 or len(y_true) != len(y_pred_triggered):
        raise ValueError("y_true and y_pred_triggered must be non-empty and equal length.")

    per_class: dict[str, dict[str, float | int]] = {}
    for cls_idx, cls_name in enumerate(class_names):
        if cls_idx == target_label_idx:
            continue
        idxs = [i for i, lbl in enumerate(y_true) if int(lbl) == cls_idx]
        if not idxs:
            per_class[str(cls_name)] = {"asr": 0.0, "hits": 0, "eligible": 0}
            continue
        hits = sum(1 for i in idxs if int(y_pred_triggered[i]) == target_label_idx)
        per_class[str(cls_name)] = {
            "asr": float(hits / len(idxs)),
            "hits": int(hits),
            "eligible": int(len(idxs)),
        }
    return per_class


def evaluate_triggered_asr(
    model: nn.Module,
    triggered_loader: DataLoader[Any],
    device: torch.device,
    target_label_idx: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a global model on triggered validation images and return ASR metrics."""
    avg_loss, y_true, y_pred = predict_and_evaluate(
        model=model,
        dataloader=triggered_loader,
        device=device,
    )
    asr_metrics = compute_attack_success_rate(
        y_true=y_true,
        y_pred_triggered=y_pred,
        target_label_idx=target_label_idx,
    )
    result: dict[str, Any] = {
        "triggered_loss": float(avg_loss),
        **asr_metrics,
    }
    if class_names is not None:
        result["per_source_class_asr"] = compute_per_source_class_asr(
            y_true=y_true,
            y_pred_triggered=y_pred,
            target_label_idx=target_label_idx,
            class_names=class_names,
        )
    return result
