"""PyTorch Dataset and DataLoader helpers for HAM10000."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from hatfl.utils.paths import ProjectPaths, get_paths

HAM10000_CLASSES: tuple[str, ...] = (
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
)


def build_label_mapping(
    class_names: Sequence[str] = HAM10000_CLASSES,
) -> tuple[dict[str, int], dict[int, str]]:
    """Create deterministic class-to-index and index-to-class mappings."""
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names must not contain duplicates.")
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    return class_to_idx, idx_to_class


CLASS_TO_IDX, IDX_TO_CLASS = build_label_mapping(HAM10000_CLASSES)


def load_split_dataframe(split: str, paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load train, val, or test split CSV from centralized ProjectPaths."""
    normalized = split.strip().lower()
    if normalized not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")
    resolved_paths = paths if paths is not None else get_paths()
    manifest_path = resolved_paths.dataset_splits_dir / f"{normalized}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    return pd.read_csv(manifest_path)


class HAM10000Dataset(Dataset[Any]):
    """PyTorch Dataset for HAM10000 resolving images via centralized ProjectPaths."""

    def __init__(
        self,
        manifest: pd.DataFrame | Path,
        images_dir: Path | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        class_names: Sequence[str] = HAM10000_CLASSES,
        return_metadata: bool = False,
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
        self.transform = transform
        self.return_metadata = return_metadata

        self.image_ids: list[str] = self.df["image_id"].astype(str).tolist()
        self.lesion_ids: list[str] = (
            self.df["lesion_id"].astype(str).tolist()
            if "lesion_id" in self.df.columns
            else [""] * len(self.df)
        )
        self.dx_labels: list[str] = self.df["dx"].astype(str).tolist()
        self.targets: list[int] = [self.class_to_idx[dx] for dx in self.dx_labels]
        self.image_paths: list[Path] = [
            self.images_dir / f"{img_id}.jpg" for img_id in self.image_ids
        ]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Any:
        img_path = self.image_paths[index]
        if not img_path.is_file():
            raise FileNotFoundError(f"HAM10000 image file not found: {img_path}")

        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")

        tensor_or_img = self.transform(rgb_image) if self.transform is not None else rgb_image
        label = self.targets[index]

        if self.return_metadata:
            meta = {
                "image_id": self.image_ids[index],
                "lesion_id": self.lesion_ids[index],
                "dx": self.dx_labels[index],
            }
            return tensor_or_img, label, meta
        return tensor_or_img, label


def create_dataloader(
    dataset: Dataset[Any],
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[Any]:
    """Create a PyTorch DataLoader with explicit deterministic options."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
