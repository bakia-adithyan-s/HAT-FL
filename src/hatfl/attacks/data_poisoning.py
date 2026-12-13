"""Pre-training client data poisoning and triggered validation dataset helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from hatfl.attacks.triggers import apply_trigger_to_pil
from hatfl.data.ham10000 import HAM10000_CLASSES, build_label_mapping
from hatfl.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from hatfl.utils.paths import ProjectPaths, get_paths


def select_poison_indices(
    num_samples: int,
    poison_rate: float,
    seed: int = 42,
) -> list[int]:
    """Deterministically select sample indices over all client samples for poisoning.

    Poison count is computed over all `num_samples` in the client's local training
    partition: `n_poison = int(round(poison_rate * num_samples))`.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}.")
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError(f"poison_rate must be in [0.0, 1.0], got {poison_rate}.")

    if num_samples == 0 or poison_rate == 0.0:
        return []

    n_poison = int(round(poison_rate * num_samples))
    if n_poison == 0:
        return []
    n_poison = min(n_poison, num_samples)

    rng = np.random.default_rng(seed)
    chosen = rng.choice(num_samples, size=n_poison, replace=False)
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

        if images_dir is not None:
            self.images_dir = images_dir
        else:
            resolved_paths = paths if paths is not None else get_paths()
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
        self.trigger_type = trigger_type
        self.trigger_size = trigger_size
        self.trigger_position = trigger_position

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
            )

        tensor_img = self.tensor_transform(pil_img)
        return tensor_img, self.effective_targets[index]
