"""HAM10000 metadata validation and lesion-grouped stratified splitting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_METADATA_COLUMNS: frozenset[str] = frozenset({"image_id", "lesion_id", "dx"})


@dataclass(frozen=True)
class SplitSummary:
    """Summary statistics for a single dataset split."""

    name: str
    num_images: int
    num_lesions: int
    image_fraction: float
    lesion_fraction: float
    class_counts: dict[str, int]
    class_fractions: dict[str, float]


@dataclass(frozen=True)
class SplitResult:
    """Validated train/validation/test DataFrames and summary statistics."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    summaries: dict[str, SplitSummary]
    global_class_counts: dict[str, int]
    global_class_fractions: dict[str, float]
    total_images: int
    total_lesions: int


def _validate_metadata_invariants(
    df: pd.DataFrame,
    expected_classes: Sequence[str] | None = None,
) -> None:
    """Validate required columns, uniqueness, non-null invariants, and single dx per lesion."""
    missing_columns = REQUIRED_METADATA_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required metadata columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Metadata table is empty.")

    for col in ("image_id", "lesion_id", "dx"):
        if df[col].isna().any():
            raise ValueError(f"Metadata column '{col}' contains missing/null values.")

    if df["image_id"].duplicated().any():
        dup_count = int(df["image_id"].duplicated().sum())
        raise ValueError(f"Duplicate image_id values found ({dup_count} duplicates).")

    lesion_dx_counts = df.groupby("lesion_id")["dx"].nunique()
    multi_dx_lesions = lesion_dx_counts[lesion_dx_counts > 1]
    if not multi_dx_lesions.empty:
        sample = list(multi_dx_lesions.index[:5])
        raise ValueError(
            f"Found {len(multi_dx_lesions)} lesions with multiple diagnoses (sample: {sample})."
        )

    if expected_classes is not None:
        allowed = set(expected_classes)
        observed = set(df["dx"].unique())
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(f"Unexpected diagnosis labels found: {sorted(unexpected)}")


def load_and_validate_metadata(
    metadata_path: Path,
    images_dir: Path,
    expected_classes: Sequence[str] | None = None,
    verify_images: bool = True,
) -> pd.DataFrame:
    """Load HAM10000 metadata CSV, validate invariants, and verify image files."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    _validate_metadata_invariants(df, expected_classes=expected_classes)

    df = df.copy()
    df["image_path"] = df["image_id"].apply(lambda img_id: str(images_dir / f"{img_id}.jpg"))

    if verify_images:
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        missing_mask = ~df["image_path"].apply(lambda p: Path(p).is_file())
        if missing_mask.any():
            missing_ids = df.loc[missing_mask, "image_id"].head(5).tolist()
            raise FileNotFoundError(
                f"{int(missing_mask.sum())} metadata records have missing image files "
                f"(sample IDs: {missing_ids})."
            )

    return df


def validate_splits(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    ratio_tolerance: float = 0.02,
    class_tolerance: float = 0.02,
) -> None:
    """Validate lesion isolation, exact image coverage, and split/class proportions."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split_df in splits.items():
        if split_df.empty:
            raise ValueError(f"Split '{name}' is empty.")

    # 1. Lesion-level isolation
    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    if not train_lesions.isdisjoint(val_lesions):
        raise ValueError("Lesion leakage detected between train and val splits.")
    if not train_lesions.isdisjoint(test_lesions):
        raise ValueError("Lesion leakage detected between train and test splits.")
    if not val_lesions.isdisjoint(test_lesions):
        raise ValueError("Lesion leakage detected between val and test splits.")

    # 2. Exact image assignment without drops or duplicates
    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])
    all_split_ids = train_ids | val_ids | test_ids
    expected_ids = set(full_df["image_id"])

    total_split_rows = len(train_df) + len(val_df) + len(test_df)
    if total_split_rows != len(full_df) or all_split_ids != expected_ids:
        raise ValueError(
            f"Split image coverage mismatch: expected {len(full_df)} unique images, "
            f"got {total_split_rows} rows and {len(all_split_ids)} unique IDs."
        )

    # 3. Split proportion tolerance
    total = len(full_df)
    actual_ratios = (len(train_df) / total, len(val_df) / total, len(test_df) / total)
    for split_name, actual, target in zip(
        ("train", "val", "test"), actual_ratios, target_ratios, strict=True
    ):
        if abs(actual - target) > ratio_tolerance:
            raise ValueError(
                f"Split '{split_name}' proportion {actual:.4f} deviates from target "
                f"{target:.4f} by more than tolerance {ratio_tolerance:.4f}."
            )

    # 4. Class distribution tolerance
    global_dist = full_df["dx"].value_counts(normalize=True)
    for split_name, split_df in splits.items():
        split_dist = split_df["dx"].value_counts(normalize=True)
        for cls_name, global_prop in global_dist.items():
            split_prop = float(split_dist.get(cls_name, 0.0))
            if abs(split_prop - float(global_prop)) > class_tolerance:
                raise ValueError(
                    f"Split '{split_name}' class '{cls_name}' proportion {split_prop:.4f} "
                    f"deviates from global {float(global_prop):.4f} by more than "
                    f"tolerance {class_tolerance:.4f}."
                )


def _build_split_summary(
    name: str,
    split_df: pd.DataFrame,
    total_images: int,
    total_lesions: int,
    class_order: Sequence[str],
) -> SplitSummary:
    counts = split_df["dx"].value_counts().to_dict()
    n_imgs = len(split_df)
    n_lesions = int(split_df["lesion_id"].nunique())
    class_counts = {cls_name: int(counts.get(cls_name, 0)) for cls_name in class_order}
    class_fractions = {
        cls_name: (class_counts[cls_name] / n_imgs if n_imgs > 0 else 0.0)
        for cls_name in class_order
    }
    return SplitSummary(
        name=name,
        num_images=n_imgs,
        num_lesions=n_lesions,
        image_fraction=n_imgs / total_images,
        lesion_fraction=n_lesions / total_lesions,
        class_counts=class_counts,
        class_fractions=class_fractions,
    )


def create_lesion_grouped_splits(
    df: pd.DataFrame,
    n_splits: int = 20,
    train_folds: int = 14,
    val_folds: int = 3,
    test_folds: int = 3,
    random_state: int = 42,
    expected_classes: Sequence[str] | None = None,
    ratio_tolerance: float = 0.02,
    class_tolerance: float = 0.02,
) -> SplitResult:
    """Create validated lesion-grouped stratified splits using StratifiedGroupKFold."""
    _validate_metadata_invariants(df, expected_classes=expected_classes)

    if n_splits < 3:
        raise ValueError(f"n_splits must be >= 3, got {n_splits}.")
    if train_folds <= 0 or val_folds <= 0 or test_folds <= 0:
        raise ValueError("train_folds, val_folds, and test_folds must all be positive.")
    if train_folds + val_folds + test_folds != n_splits:
        raise ValueError(
            f"Fold counts ({train_folds} + {val_folds} + {test_folds}) must equal "
            f"n_splits ({n_splits})."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_test_indices = [
        test_idx for _, test_idx in splitter.split(df["image_id"], df["dx"], df["lesion_id"])
    ]

    train_end = train_folds
    val_end = train_folds + val_folds

    train_indices = np.concatenate(fold_test_indices[:train_end])
    val_indices = np.concatenate(fold_test_indices[train_end:val_end])
    test_indices = np.concatenate(fold_test_indices[val_end:])

    train_df = df.iloc[train_indices].copy().reset_index(drop=True)
    val_df = df.iloc[val_indices].copy().reset_index(drop=True)
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)

    target_ratios = (train_folds / n_splits, val_folds / n_splits, test_folds / n_splits)
    validate_splits(
        full_df=df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        target_ratios=target_ratios,
        ratio_tolerance=ratio_tolerance,
        class_tolerance=class_tolerance,
    )

    class_order = (
        list(expected_classes)
        if expected_classes is not None
        else sorted(df["dx"].unique().tolist())
    )
    total_images = len(df)
    total_lesions = int(df["lesion_id"].nunique())
    global_counts_raw = df["dx"].value_counts().to_dict()
    global_class_counts = {c: int(global_counts_raw.get(c, 0)) for c in class_order}
    global_class_fractions = {c: global_class_counts[c] / total_images for c in class_order}

    summaries = {
        "train": _build_split_summary("train", train_df, total_images, total_lesions, class_order),
        "val": _build_split_summary("val", val_df, total_images, total_lesions, class_order),
        "test": _build_split_summary("test", test_df, total_images, total_lesions, class_order),
    }

    return SplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        summaries=summaries,
        global_class_counts=global_class_counts,
        global_class_fractions=global_class_fractions,
        total_images=total_images,
        total_lesions=total_lesions,
    )


def format_split_report(result: SplitResult) -> str:
    """Format a human-readable summary of split sizes, lesion counts, and class balance."""
    lines = [
        "========== HAM10000 LESION-GROUPED SPLIT SUMMARY ==========",
        f"Total images: {result.total_images} | Total unique lesions: {result.total_lesions}",
    ]
    for key in ("train", "val", "test"):
        s = result.summaries[key]
        lines.append(
            f"\n[{s.name.upper()}] images={s.num_images} ({s.image_fraction * 100:.2f}%), "
            f"lesions={s.num_lesions} ({s.lesion_fraction * 100:.2f}%)"
        )
        cls_parts = [
            f"{cls_name}: {s.class_counts[cls_name]} ({s.class_fractions[cls_name] * 100:.2f}%)"
            for cls_name in s.class_counts
        ]
        lines.append("  " + " | ".join(cls_parts))

    lines.append("\n[GLOBAL] " + " | ".join(
        f"{c}: {result.global_class_counts[c]} ({result.global_class_fractions[c] * 100:.2f}%)"
        for c in result.global_class_counts
    ))
    lines.append("Lesion overlap across splits: NONE | Image duplication: NONE")
    return "\n".join(lines)


def save_splits(
    result: SplitResult,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write train/val/test CSV manifests to output_dir, guarding against accidental overwrites."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "train": output_dir / "train.csv",
        "val": output_dir / "val.csv",
        "test": output_dir / "test.csv",
    }

    if not overwrite:
        existing = [str(path) for path in targets.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing split CSVs without overwrite=True: "
                + ", ".join(existing)
            )

    result.train_df.to_csv(targets["train"], index=False)
    result.val_df.to_csv(targets["val"], index=False)
    result.test_df.to_csv(targets["test"], index=False)
    return targets
