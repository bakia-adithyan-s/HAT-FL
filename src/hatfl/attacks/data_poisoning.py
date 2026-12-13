"""Pre-training client data poisoning and triggered validation dataset helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from hatfl.attacks.triggers import (
    DEFAULT_GAUSSIAN_NOISE_MEAN,
    DEFAULT_GAUSSIAN_NOISE_STD,
    DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    DEFAULT_RANDBLEND_ALPHA,
    DEFAULT_RANDOM_PATCH_SIZES,
    SUPPORTED_RANDOM_PATCH_POSITIONS,
    SUPPORTED_TRIGGER_POSITIONS,
    SUPPORTED_TRIGGER_TYPES,
    apply_trigger_to_pil,
    load_randblend_reference,
)
from hatfl.data.ham10000 import HAM10000_CLASSES, build_label_mapping
from hatfl.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from hatfl.utils.paths import ProjectPaths, get_paths


def select_poison_indices(
    num_samples: int,
    poison_rate: float,
    seed: int = 42,
    *,
    labels: Sequence[str] | None = None,
    target_class: str | None = None,
    poison_over_all_samples: bool = True,
) -> list[int]:
    """Deterministically select sample indices for data poisoning.

    When `poison_over_all_samples=True` (default Milestone 3 convention), poison count
    is `int(round(poison_rate * num_samples))` sampled over all client training samples.
    When `poison_over_all_samples=False`, only non-target samples (`label != target_class`)
    are eligible and the count is computed over those eligible non-target samples.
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


def build_pil_stage_transform(split: str, image_size: int = 224) -> transforms.Compose:
    """Build the PIL-space resize and optional training augmentation pipeline."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}.")

    normalized = split.strip().lower()
    if normalized == "train":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ]
        )
    if normalized in {"val", "test", "eval"}:
        return transforms.Compose([transforms.Resize((image_size, image_size))])
    raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', 'test', or 'eval'.")


def build_tensor_normalize_transform() -> transforms.Compose:
    """Build the tensor conversion and ImageNet normalization stage applied after triggers."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PoisonedHAM10000Dataset(Dataset[Any]):
    """HAM10000 Dataset supporting pixel-space trigger injection and target label flipping.

    Never modifies image files or CSV manifests on disk.
    """

    def __init__(
        self,
        manifest: pd.DataFrame | Path,
        images_dir: Path | None = None,
        split: str = "train",
        image_size: int = 224,
        class_names: Sequence[str] = HAM10000_CLASSES,
        poison_indices: Sequence[int] = (),
        target_class: str | None = None,
        replace_labels: bool = True,
        trigger_type: str = "checkerboard",
        trigger_size: int = 5,
        trigger_position: str = "bottom-right",
        trigger_seed: int = 42,
        allowed_patch_sizes: Sequence[int] = DEFAULT_RANDOM_PATCH_SIZES,
        noise_mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN,
        noise_std: float = DEFAULT_GAUSSIAN_NOISE_STD,
        noise_support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT,
        randblend_reference_path: Path | str | None = None,
        randblend_alpha: float = DEFAULT_RANDBLEND_ALPHA,
        randblend_sha256: str | None = None,
        trigger_light_value: int = 255,
        trigger_dark_value: int = 0,
        paths: ProjectPaths | None = None,
    ) -> None:
        if isinstance(manifest, Path):
            if not manifest.is_file():
                raise FileNotFoundError(f"Manifest CSV not found: {manifest}")
            df = pd.read_csv(manifest)
        else:
            df = manifest.copy()

        required = {"image_id", "dx"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        self.class_names = tuple(class_names)
        self.class_to_idx, self.idx_to_class = build_label_mapping(self.class_names)

        unknown_labels = set(df["dx"].unique()) - set(self.class_to_idx)
        if unknown_labels:
            raise ValueError(f"Manifest contains unknown labels: {sorted(unknown_labels)}")

        resolved_paths = paths
        if images_dir is not None:
            self.images_dir = images_dir
        else:
            if resolved_paths is None:
                resolved_paths = get_paths()
            self.images_dir = resolved_paths.dataset_images_dir

        self.df = df.reset_index(drop=True)
        self.image_ids: list[str] = self.df["image_id"].astype(str).tolist()
        self.dx_labels: list[str] = self.df["dx"].astype(str).tolist()
        self.original_targets: list[int] = [self.class_to_idx[dx] for dx in self.dx_labels]
        self.image_paths: list[Path] = [
            self.images_dir / f"{img_id}.jpg" for img_id in self.image_ids
        ]

        self.poison_indices: set[int] = {int(i) for i in poison_indices}
        for idx in self.poison_indices:
            if not 0 <= idx < len(self.df):
                raise IndexError(
                    f"Poison index {idx} out of range for dataset of length {len(self.df)}."
                )

        self.replace_labels = replace_labels
        self.target_class = target_class
        if self.poison_indices and self.replace_labels:
            if target_class is None or target_class not in self.class_to_idx:
                raise ValueError(
                    f"Invalid target_class '{target_class}' for classes {self.class_names}."
                )
            self.target_label_idx: int | None = self.class_to_idx[target_class]
        elif target_class is not None:
            if target_class not in self.class_to_idx:
                raise ValueError(
                    f"Invalid target_class '{target_class}' for classes {self.class_names}."
                )
            self.target_label_idx = self.class_to_idx[target_class]
        else:
            self.target_label_idx = None

        self.effective_targets: list[int] = list(self.original_targets)
        self.num_label_flipped = 0
        if self.replace_labels and self.target_label_idx is not None:
            for idx in self.poison_indices:
                if self.effective_targets[idx] != self.target_label_idx:
                    self.num_label_flipped += 1
                self.effective_targets[idx] = self.target_label_idx

        self.pil_transform = build_pil_stage_transform(split=split, image_size=image_size)
        self.tensor_transform = build_tensor_normalize_transform()

        t_type = trigger_type.strip().lower()
        if t_type not in SUPPORTED_TRIGGER_TYPES:
            raise ValueError(
                f"Unsupported trigger_type '{trigger_type}'. "
                f"Expected one of {SUPPORTED_TRIGGER_TYPES}."
            )
        self.trigger_type = t_type
        self.trigger_size = int(trigger_size)
        self.trigger_position = trigger_position.strip().lower()
        self.trigger_seed = int(trigger_seed)
        self.allowed_patch_sizes = tuple(int(s) for s in allowed_patch_sizes)
        self.noise_mean = float(noise_mean)
        self.noise_std = float(noise_std)
        self.noise_support = noise_support.strip().lower()
        self.randblend_alpha = float(randblend_alpha)
        self.randblend_sha256 = randblend_sha256
        self.trigger_light_value = int(trigger_light_value)
        self.trigger_dark_value = int(trigger_dark_value)

        if self.trigger_type == "checkerboard":
            if self.trigger_position not in SUPPORTED_TRIGGER_POSITIONS:
                raise ValueError(
                    f"Unsupported checkerboard trigger_position '{trigger_position}'."
                )
            if not 1 <= self.trigger_size <= image_size:
                raise ValueError(
                    f"trigger_size must be in [1, {image_size}], got {self.trigger_size}."
                )
        elif self.trigger_type == "random_patch":
            if self.trigger_position not in SUPPORTED_RANDOM_PATCH_POSITIONS:
                raise ValueError(
                    f"Unsupported random_patch position '{trigger_position}'. "
                    f"Expected one of {SUPPORTED_RANDOM_PATCH_POSITIONS}."
                )
            if not self.allowed_patch_sizes:
                raise ValueError("allowed_patch_sizes must be non-empty.")
            for p_size in self.allowed_patch_sizes:
                if not 1 <= p_size <= image_size:
                    raise ValueError(
                        f"Patch size {p_size} must be in [1, {image_size}]."
                    )
        elif self.trigger_type == "gaussian_noise":
            if self.noise_support != "full_image":
                raise ValueError(
                    f"Unsupported Gaussian noise spatial support '{noise_support}'."
                )
            if not math.isfinite(self.noise_mean):
                raise ValueError(f"noise_mean must be finite, got {self.noise_mean}.")
            if not math.isfinite(self.noise_std) or self.noise_std <= 0.0:
                raise ValueError(f"noise_std must be > 0.0, got {self.noise_std}.")

        self._randblend_ref_arr: np.ndarray | None = None
        if self.trigger_type == "randblend":
            if not math.isfinite(self.randblend_alpha) or not 0.0 < self.randblend_alpha <= 1.0:
                raise ValueError(
                    f"randblend_alpha must be in (0.0, 1.0], got {self.randblend_alpha}."
                )
            if randblend_reference_path is None:
                raise ValueError("randblend_reference_path is required for 'randblend' trigger.")
            ref_path = Path(randblend_reference_path)
            if not ref_path.is_absolute():
                if resolved_paths is None:
                    resolved_paths = get_paths()
                ref_path = resolved_paths.project_root / ref_path
            self._randblend_ref_arr, verified_sha = load_randblend_reference(
                ref_path, expected_sha256=self.randblend_sha256
            )
            self.randblend_sha256 = verified_sha

    @property
    def num_poisoned(self) -> int:
        return len(self.poison_indices)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        img_path = self.image_paths[index]
        if not img_path.is_file():
            raise FileNotFoundError(f"HAM10000 image file not found: {img_path}")

        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")

        pil_img = self.pil_transform(rgb_image)
        if index in self.poison_indices:
            pil_img = apply_trigger_to_pil(
                pil_img,
                trigger_type=self.trigger_type,
                trigger_size=self.trigger_size,
                position=self.trigger_position,
                light_value=self.trigger_light_value,
                dark_value=self.trigger_dark_value,
                experiment_seed=self.trigger_seed,
                image_id=self.image_ids[index],
                allowed_patch_sizes=self.allowed_patch_sizes,
                noise_mean=self.noise_mean,
                noise_std=self.noise_std,
                noise_support=self.noise_support,
                randblend_reference=self._randblend_ref_arr,
                randblend_alpha=self.randblend_alpha,
                randblend_sha256=self.randblend_sha256,
            )

        tensor_img = self.tensor_transform(pil_img)
        return tensor_img, self.effective_targets[index]
