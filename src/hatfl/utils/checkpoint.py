"""Model checkpoint saving and loading helpers stored under HATFL_CHECKPOINT_ROOT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    checkpoint_dir: Path,
    filename: str,
    round_idx: int,
    metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> Path:
    """Save a model checkpoint with round metadata and metrics outside the Git repo."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / filename

    payload: dict[str, Any] = {
        "round": int(round_idx),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": metrics or {},
        "config": config or {},
        "seed": seed,
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a saved HAT-FL checkpoint and optionally restore model weights."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if model is not None:
        model.load_state_dict(payload["model_state_dict"])
    return payload
