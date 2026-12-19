"""Dataset-agnostic pre-training poison sample index selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def select_poison_indices(
    num_samples: int,
    poison_rate: float,
    seed: int = 42,
    *,
    labels: Sequence[str] | None = None,
    target_class: str | None = None,
    poison_over_all_samples: bool = False,
) -> list[int]:
    """Deterministically select sample indices for data poisoning.

    When `poison_over_all_samples=False` (default for the redesigned M3 suite), only
    non-target samples (`label != target_class`) are eligible and the count is
    `int(round(poison_rate * len(eligible_non_target)))`.
    When `poison_over_all_samples=True`, selection covers all client training samples.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}.")
    if not math.isfinite(poison_rate) or not 0.0 <= poison_rate <= 1.0:
        raise ValueError(f"poison_rate must be in [0.0, 1.0], got {poison_rate}.")
    if not isinstance(poison_over_all_samples, bool):
        raise ValueError(
            f"poison_over_all_samples must be a bool, got {type(poison_over_all_samples).__name__}."
        )

    if num_samples == 0 or poison_rate == 0.0:
        return []

    if poison_over_all_samples:
        candidate_indices = list(range(num_samples))
    else:
        if labels is None or target_class is None:
            raise ValueError(
                "labels and target_class are required when poison_over_all_samples=False."
            )
        if len(labels) != num_samples:
            raise ValueError(
                f"Length mismatch: len(labels)={len(labels)} != num_samples={num_samples}."
            )
        candidate_indices = [
            idx for idx, label in enumerate(labels) if str(label) != str(target_class)
        ]

    if not candidate_indices:
        return []

    n_poison = int(round(poison_rate * len(candidate_indices)))
    if n_poison == 0:
        return []
    n_poison = min(n_poison, len(candidate_indices))

    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidate_indices, size=n_poison, replace=False)
    return sorted(int(idx) for idx in chosen)
