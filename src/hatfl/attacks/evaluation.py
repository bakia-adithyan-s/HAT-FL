"""Triggered validation dataloader and Attack Success Rate (ASR) evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hatfl.attacks.attack_config import AttackConfig
from hatfl.attacks.data_poisoning import PoisonedHAM10000Dataset
from hatfl.data.ham10000 import HAM10000_CLASSES, create_dataloader
from hatfl.models.model_utils import predict_and_evaluate
from hatfl.utils.paths import ProjectPaths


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


def create_triggered_validation_dataloader(
    val_df: pd.DataFrame,
    images_dir: Path,
    attack_cfg: AttackConfig,
    class_names: Sequence[str] = HAM10000_CLASSES,
    image_size: int = 224,
    batch_size: int = 32,
    pin_memory: bool = False,
    paths: ProjectPaths | None = None,
) -> DataLoader[Any]:
    """Create a triggered validation DataLoader preserving original true labels."""
    all_indices = list(range(len(val_df)))
    triggered_ds = PoisonedHAM10000Dataset(
        manifest=val_df,
        images_dir=images_dir,
        split="val",
        image_size=image_size,
        class_names=class_names,
        poison_indices=all_indices,
        target_class=attack_cfg.target_class,
        replace_labels=False,
        trigger_type=attack_cfg.trigger_type,
        trigger_size=attack_cfg.trigger_size,
        trigger_position=attack_cfg.trigger_position,
        trigger_seed=attack_cfg.trigger_seed,
        allowed_patch_sizes=attack_cfg.allowed_patch_sizes,
        noise_mean=attack_cfg.noise_mean,
        noise_std=attack_cfg.noise_std,
        noise_support=attack_cfg.noise_support,
        randblend_reference_path=attack_cfg.randblend_reference_path,
        randblend_alpha=attack_cfg.randblend_alpha,
        randblend_sha256=attack_cfg.randblend_reference_sha256,
        trigger_light_value=attack_cfg.trigger_light_value,
        trigger_dark_value=attack_cfg.trigger_dark_value,
        paths=paths,
    )
    return create_dataloader(
        triggered_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )


def evaluate_triggered_asr(
    model: nn.Module,
    triggered_loader: DataLoader[Any],
    device: torch.device,
    target_label_idx: int,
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
    return {
        "triggered_loss": float(avg_loss),
        **asr_metrics,
    }
