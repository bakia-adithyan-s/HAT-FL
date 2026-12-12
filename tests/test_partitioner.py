"""Synthetic unit tests for lesion-grouped non-IID Dirichlet federated partitioning."""

from __future__ import annotations

import pandas as pd
import pytest

from hatfl.data.partitioner import (
    format_partition_report,
    partition_dirichlet_lesion_grouped,
)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def _make_train_df(num_lesions: int = 500) -> pd.DataFrame:
    pattern = (
        ["nv"] * 12
        + ["mel"] * 3
        + ["bkl"] * 2
        + ["bcc"] * 1
        + ["akiec"] * 1
        + ["vasc"] * 1
        + ["df"] * 1
    )
    rows: list[dict[str, object]] = []
    img_counter = 0
    for lesion_idx in range(num_lesions):
        lid = f"HAM_{lesion_idx:05d}"
        dx = pattern[lesion_idx % len(pattern)]
        for _ in range(1 + (lesion_idx % 3)):
            rows.append({"lesion_id": lid, "image_id": f"ISIC_{img_counter:07d}", "dx": dx})
            img_counter += 1
    return pd.DataFrame(rows)


def test_dirichlet_partitioner_isolates_lesions_and_enforces_min_size() -> None:
    df = _make_train_df(num_lesions=500)
    result = partition_dirichlet_lesion_grouped(
        df=df,
        num_clients=20,
        alpha=0.5,
        min_samples_per_client=10,
        seed=42,
        class_names=CLASSES,
    )

    assert len(result.client_manifests) == 20
    assert result.stats.total_images == len(df)
    assert result.stats.total_lesions == df["lesion_id"].nunique()
    assert result.stats.min_images >= 10

    seen_lesions: set[str] = set()
    seen_images: set[str] = set()
    for cid, cdf in result.client_manifests.items():
        assert len(cdf) >= 10, f"Client {cid} below minimum size"
        c_lesions = set(cdf["lesion_id"])
        assert seen_lesions.isdisjoint(c_lesions)
        seen_lesions |= c_lesions
        seen_images |= set(cdf["image_id"])

    assert seen_lesions == set(df["lesion_id"])
    assert seen_images == set(df["image_id"])

    report = format_partition_report(result)
    assert "DIRICHLET LESION-GROUPED PARTITION SUMMARY" in report


def test_dirichlet_partitioner_is_deterministic_and_preserves_heterogeneity() -> None:
    df = _make_train_df(num_lesions=400)
    r1 = partition_dirichlet_lesion_grouped(
        df, num_clients=20, alpha=0.5, min_samples_per_client=10, seed=42, class_names=CLASSES
    )
    r2 = partition_dirichlet_lesion_grouped(
        df, num_clients=20, alpha=0.5, min_samples_per_client=10, seed=42, class_names=CLASSES
    )

    for cid in range(20):
        assert (
            r1.client_manifests[cid]["image_id"].tolist()
            == r2.client_manifests[cid]["image_id"].tolist()
        )

    # With alpha=0.5, client sizes and class distributions should vary meaningfully (non-IID).
    assert r1.stats.std_images > 0.0
    assert r1.stats.max_images > r1.stats.min_images


def test_dirichlet_partitioner_rejects_impossible_min_size() -> None:
    df = _make_train_df(num_lesions=20)
    with pytest.raises(ValueError, match="Total samples"):
        partition_dirichlet_lesion_grouped(
            df, num_clients=20, alpha=0.5, min_samples_per_client=50, seed=42
        )
