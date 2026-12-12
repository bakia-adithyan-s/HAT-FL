"""Synthetic unit tests for HAM10000 preprocessing, splitting, dataset, and transforms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from hatfl.data import (
    HAM10000Dataset,
    build_label_mapping,
    create_dataloader,
    create_lesion_grouped_splits,
    get_transforms,
    load_and_validate_metadata,
    partition_dirichlet_lesion_grouped,
    save_splits,
)
from hatfl.utils import ProjectPaths

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def _make_synthetic_ham_df(num_lesions: int = 420) -> pd.DataFrame:
    """Create synthetic HAM10000-like metadata with multi-image lesions and 7 classes."""
    rows: list[dict[str, object]] = []
    # Proportionally distribute 7 classes across lesions
    class_pattern = (
        ["nv"] * 12
        + ["mel"] * 3
        + ["bkl"] * 2
        + ["bcc"] * 1
        + ["akiec"] * 1
        + ["vasc"] * 1
        + ["df"] * 1
    )
    img_counter = 0
    for lesion_idx in range(num_lesions):
        lesion_id = f"HAM_{lesion_idx:05d}"
        dx = class_pattern[lesion_idx % len(class_pattern)]
        n_imgs = 1 + (lesion_idx % 3)  # 1, 2, or 3 images per lesion
        for _ in range(n_imgs):
            rows.append(
                {
                    "lesion_id": lesion_id,
                    "image_id": f"ISIC_{img_counter:07d}",
                    "dx": dx,
                    "dx_type": "histo",
                    "age": 45.0,
                    "sex": "female",
                    "localization": "back",
                    "dataset": "synthetic",
                }
            )
            img_counter += 1
    return pd.DataFrame(rows)


def test_create_lesion_grouped_splits_70_15_15() -> None:
    df = _make_synthetic_ham_df(num_lesions=630)
    result = create_lesion_grouped_splits(
        df=df,
        n_splits=20,
        train_folds=14,
        val_folds=3,
        test_folds=3,
        random_state=42,
        expected_classes=CLASSES,
        ratio_tolerance=0.02,
        class_tolerance=0.03,
    )

    assert len(result.train_df) + len(result.val_df) + len(result.test_df) == len(df)
    train_lesions = set(result.train_df["lesion_id"])
    val_lesions = set(result.val_df["lesion_id"])
    test_lesions = set(result.test_df["lesion_id"])
    assert train_lesions.isdisjoint(val_lesions)
    assert train_lesions.isdisjoint(test_lesions)
    assert val_lesions.isdisjoint(test_lesions)

    assert abs(result.summaries["train"].image_fraction - 0.70) < 0.02
    assert abs(result.summaries["val"].image_fraction - 0.15) < 0.02
    assert abs(result.summaries["test"].image_fraction - 0.15) < 0.02


def test_create_lesion_grouped_splits_is_deterministic() -> None:
    df = _make_synthetic_ham_df(num_lesions=420)
    r1 = create_lesion_grouped_splits(
        df, random_state=42, ratio_tolerance=0.03, class_tolerance=0.03
    )
    r2 = create_lesion_grouped_splits(
        df, random_state=42, ratio_tolerance=0.03, class_tolerance=0.03
    )
    assert r1.train_df["image_id"].tolist() == r2.train_df["image_id"].tolist()
    assert r1.val_df["image_id"].tolist() == r2.val_df["image_id"].tolist()
    assert r1.test_df["image_id"].tolist() == r2.test_df["image_id"].tolist()


def test_validation_rejects_duplicate_ids_and_conflicting_lesion_dx() -> None:
    df = _make_synthetic_ham_df(num_lesions=40)

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate image_id"):
        create_lesion_grouped_splits(dup_df)

    conflict_df = df.copy()
    multi_lesion = (
        conflict_df.groupby("lesion_id").filter(lambda g: len(g) > 1)["lesion_id"].iloc[0]
    )
    idx = conflict_df.index[conflict_df["lesion_id"] == multi_lesion][0]
    conflict_df.loc[idx, "dx"] = "vasc" if conflict_df.loc[idx, "dx"] != "vasc" else "mel"
    with pytest.raises(ValueError, match="multiple diagnoses"):
        create_lesion_grouped_splits(conflict_df)


def test_load_and_validate_metadata_checks_missing_images(tmp_path: Path) -> None:
    df = _make_synthetic_ham_df(num_lesions=10)
    meta_path = tmp_path / "HAM10000_metadata"
    img_dir = tmp_path / "extracted"
    img_dir.mkdir()
    df.to_csv(meta_path, index=False)

    with pytest.raises(FileNotFoundError, match="missing image files"):
        load_and_validate_metadata(meta_path, img_dir, expected_classes=CLASSES, verify_images=True)

    for img_id in df["image_id"]:
        (img_dir / f"{img_id}.jpg").write_bytes(b"fake")

    loaded = load_and_validate_metadata(
        meta_path, img_dir, expected_classes=CLASSES, verify_images=True
    )
    assert len(loaded) == len(df)
    assert "image_path" in loaded.columns


def test_save_splits_guards_against_accidental_overwrite(tmp_path: Path) -> None:
    df = _make_synthetic_ham_df(num_lesions=420)
    result = create_lesion_grouped_splits(df, ratio_tolerance=0.03, class_tolerance=0.03)
    out_dir = tmp_path / "splits"

    written = save_splits(result, out_dir, overwrite=False)
    assert all(p.is_file() for p in written.values())

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_splits(result, out_dir, overwrite=False)

    save_splits(result, out_dir, overwrite=True)


def test_label_mapping_and_transforms() -> None:
    class_to_idx, idx_to_class = build_label_mapping(CLASSES)
    assert len(class_to_idx) == 7
    assert class_to_idx["akiec"] == 0
    assert idx_to_class[6] == "vasc"

    train_tf = get_transforms("train", image_size=224)
    val_tf = get_transforms("val", image_size=224)
    test_tf = get_transforms("test", image_size=224)

    img = Image.new("RGB", (300, 200), color=(120, 80, 40))
    t_train = train_tf(img)
    t_val_1 = val_tf(img)
    t_val_2 = test_tf(img)

    assert isinstance(t_train, torch.Tensor)
    assert t_train.shape == (3, 224, 224)
    assert t_val_1.shape == (3, 224, 224)
    assert torch.allclose(t_val_1, t_val_2)

    with pytest.raises(ValueError, match="Unsupported split"):
        get_transforms("invalid_split")


def test_ham10000_dataset_resolves_paths_and_loads_batches(tmp_path: Path) -> None:
    data_root = tmp_path / "HAM10000"
    images_dir = data_root / "extracted"
    images_dir.mkdir(parents=True)

    df = _make_synthetic_ham_df(num_lesions=14)
    for i, img_id in enumerate(df["image_id"]):
        Image.new("RGB", (64, 48), color=(i % 255, 50, 100)).save(images_dir / f"{img_id}.jpg")

    # Even if CSV carries a stale hard-coded path, ProjectPaths must resolve dynamically.
    df_with_stale_path = df.copy()
    df_with_stale_path["image_path"] = r"C:\nonexistent\wrong.jpg"

    fake_paths = ProjectPaths(
        project_root=tmp_path / "proj",
        data_root=data_root,
        experiment_root=tmp_path / "exp",
        checkpoint_root=tmp_path / "ckpt",
    )

    dataset = HAM10000Dataset(
        manifest=df_with_stale_path,
        transform=get_transforms("val", image_size=224),
        class_names=CLASSES,
        return_metadata=True,
        paths=fake_paths,
    )
    assert len(dataset) == len(df)

    tensor_img, label, meta = dataset[0]
    assert tensor_img.shape == (3, 224, 224)
    assert 0 <= label < 7
    assert meta["image_id"] == df.iloc[0]["image_id"]
    assert meta["dx"] == df.iloc[0]["dx"]

    plain_ds = HAM10000Dataset(
        manifest=df,
        images_dir=images_dir,
        transform=get_transforms("train", image_size=224),
        class_names=CLASSES,
        return_metadata=False,
    )
    loader = create_dataloader(plain_ds, batch_size=4, shuffle=False, num_workers=0)
    batch_imgs, batch_labels = next(iter(loader))
    assert batch_imgs.shape == (4, 3, 224, 224)
    assert batch_labels.shape == (4,)


def test_end_to_end_synthetic_dataset_pipeline(tmp_path: Path) -> None:
    """Synthetic integration test: metadata -> 70/15/15 splits -> Dirichlet -> DataLoader."""
    data_root = tmp_path / "HAM10000"
    images_dir = data_root / "extracted"
    splits_dir = data_root / "splits"
    images_dir.mkdir(parents=True)

    df = _make_synthetic_ham_df(num_lesions=420)
    metadata_path = data_root / "HAM10000_metadata"
    df.to_csv(metadata_path, index=False)

    # Create tiny synthetic JPEGs for all records
    sample_img = Image.new("RGB", (32, 32), color=(90, 120, 150))
    for img_id in df["image_id"]:
        sample_img.save(images_dir / f"{img_id}.jpg")

    fake_paths = ProjectPaths(
        project_root=tmp_path / "repo",
        data_root=data_root,
        experiment_root=tmp_path / "exp",
        checkpoint_root=tmp_path / "ckpt",
    )

    validated = load_and_validate_metadata(
        metadata_path=fake_paths.dataset_metadata_file,
        images_dir=fake_paths.dataset_images_dir,
        expected_classes=CLASSES,
        verify_images=True,
    )
    split_result = create_lesion_grouped_splits(
        validated,
        n_splits=20,
        train_folds=14,
        val_folds=3,
        test_folds=3,
        random_state=42,
        expected_classes=CLASSES,
        ratio_tolerance=0.03,
        class_tolerance=0.03,
    )
    save_splits(split_result, splits_dir, overwrite=False)

    partition_result = partition_dirichlet_lesion_grouped(
        split_result.train_df,
        num_clients=20,
        alpha=0.5,
        min_samples_per_client=10,
        seed=42,
        class_names=CLASSES,
    )

    # Verify client 0 and validation split can both feed PyTorch DataLoaders
    client0_ds = HAM10000Dataset(
        manifest=partition_result.client_manifests[0],
        transform=get_transforms("train", image_size=224),
        class_names=CLASSES,
        paths=fake_paths,
    )
    val_ds = HAM10000Dataset(
        manifest=splits_dir / "val.csv",
        transform=get_transforms("val", image_size=224),
        class_names=CLASSES,
        paths=fake_paths,
    )

    c0_imgs, c0_labels = next(iter(create_dataloader(client0_ds, batch_size=8, shuffle=True)))
    val_imgs, val_labels = next(iter(create_dataloader(val_ds, batch_size=8, shuffle=False)))

    assert c0_imgs.shape == (8, 3, 224, 224)
    assert val_imgs.shape == (8, 3, 224, 224)
    assert c0_labels.dtype == torch.int64
    assert val_labels.dtype == torch.int64
