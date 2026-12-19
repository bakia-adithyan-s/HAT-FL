"""Dataset-agnostic label-mapping and PyTorch DataLoader utilities for HAT-FL."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch.utils.data import DataLoader, Dataset


def build_label_mapping(
    class_names: Sequence[str],
) -> tuple[dict[str, int], dict[int, str]]:
    """Create deterministic class-to-index and index-to-class mappings."""
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names must not contain duplicates.")
    class_to_idx = {str(name): idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: str(name) for idx, name in enumerate(class_names)}
    return class_to_idx, idx_to_class


def create_dataloader(
    dataset: Dataset[Any],
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[Any]:
    """Construct a PyTorch DataLoader with explicit Windows-safe defaults."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
