"""Lesion-grouped non-IID Dirichlet federated partitioning for HAM10000."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PartitionStats:
    """Summary statistics across all federated client partitions."""

    num_clients: int
    alpha: float
    seed: int
    min_samples_per_client: int
    total_images: int
    total_lesions: int
    client_image_counts: dict[int, int]
    client_lesion_counts: dict[int, int]
    client_class_counts: dict[int, dict[str, int]]
    min_images: int
    max_images: int
    mean_images: float
    std_images: float


@dataclass(frozen=True)
class PartitionResult:
    """Client manifests and partition statistics produced by Dirichlet partitioning."""

    client_manifests: dict[int, pd.DataFrame]
    stats: PartitionStats


def _allocate_counts(total: int, proportions: np.ndarray) -> np.ndarray:
    """Convert continuous proportions into integer counts summing to total via largest remainder."""
    raw = proportions * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for idx in order[:remainder]:
            counts[idx] += 1
    return counts


def _repair_minimum_client_sizes(
    client_lesions: dict[int, list[str]],
    lesion_dx: dict[str, str],
    lesion_sizes: dict[str, int],
    min_samples_per_client: int,
    rng: np.random.Generator,
) -> None:
    """Reassign whole lesions from the largest clients only if a client is below minimum size."""
    client_image_counts = {
        cid: sum(lesion_sizes[lid] for lid in lids) for cid, lids in client_lesions.items()
    }

    while True:
        under_min = [
            cid for cid, cnt in client_image_counts.items() if cnt < min_samples_per_client
        ]
        if not under_min:
            break

        # Target the smallest client first; donate from the largest client's most abundant class.
        recipient = min(under_min, key=lambda cid: (client_image_counts[cid], cid))
        donors = [
            cid
            for cid, cnt in client_image_counts.items()
            if cid != recipient and len(client_lesions[cid]) > 1 and cnt > min_samples_per_client
        ]
        if not donors:
            raise ValueError(
                "Unable to satisfy min_samples_per_client without emptying or shrinking "
                "another client below minimum."
            )

        donor = max(donors, key=lambda cid: (client_image_counts[cid], -cid))
        donor_lids = client_lesions[donor]

        # Count lesions per class in donor and pick from the donor's most common class.
        class_buckets: dict[str, list[str]] = {}
        for lid in donor_lids:
            class_buckets.setdefault(lesion_dx[lid], []).append(lid)

        abundant_cls = max(class_buckets, key=lambda cls_name: len(class_buckets[cls_name]))
        candidates = class_buckets[abundant_cls]
        # Pick a lesion whose removal keeps donor >= min_samples_per_client if possible.
        feasible = [
            lid
            for lid in candidates
            if client_image_counts[donor] - lesion_sizes[lid] >= min_samples_per_client
        ]
        pool = feasible if feasible else candidates
        chosen_lid = pool[int(rng.integers(0, len(pool)))]

        donor_lids.remove(chosen_lid)
        client_lesions[recipient].append(chosen_lid)
        size = lesion_sizes[chosen_lid]
        client_image_counts[donor] -= size
        client_image_counts[recipient] += size


def validate_partitions(
    source_df: pd.DataFrame,
    client_manifests: dict[int, pd.DataFrame],
    min_samples_per_client: int,
) -> None:
    """Validate lesion isolation, complete image coverage, and minimum client sizes."""
    seen_lesions: set[str] = set()
    seen_images: set[str] = set()
    total_rows = 0

    for cid, cdf in client_manifests.items():
        if len(cdf) < min_samples_per_client:
            raise ValueError(
                f"Client {cid} has {len(cdf)} samples, below minimum {min_samples_per_client}."
            )
        c_lesions = set(cdf["lesion_id"])
        overlap = seen_lesions & c_lesions
        if overlap:
            raise ValueError(
                f"Lesion leakage detected for client {cid} (sample: {sorted(overlap)[:5]})."
            )
        seen_lesions |= c_lesions

        c_images = set(cdf["image_id"])
        img_overlap = seen_images & c_images
        if img_overlap or len(c_images) != len(cdf):
            raise ValueError(f"Duplicate image assignment detected in client {cid}.")
        seen_images |= c_images
        total_rows += len(cdf)

    expected_images = set(source_df["image_id"])
    expected_lesions = set(source_df["lesion_id"])
    if total_rows != len(source_df) or seen_images != expected_images:
        raise ValueError(
            f"Partition image coverage mismatch: expected {len(source_df)}, got {total_rows}."
        )
    if seen_lesions != expected_lesions:
        raise ValueError(
            f"Partition lesion coverage mismatch: expected {len(expected_lesions)}, "
            f"got {len(seen_lesions)}."
        )


def partition_dirichlet_lesion_grouped(
    df: pd.DataFrame,
    num_clients: int = 20,
    alpha: float = 0.5,
    min_samples_per_client: int = 10,
    seed: int = 42,
    class_names: Sequence[str] | None = None,
) -> PartitionResult:
    """Partition a split DataFrame across clients using lesion-grouped Dirichlet sampling."""
    if num_clients <= 0:
        raise ValueError(f"num_clients must be positive, got {num_clients}.")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}.")
    if min_samples_per_client < 0:
        raise ValueError(f"min_samples_per_client must be >= 0, got {min_samples_per_client}.")
    if df.empty:
        raise ValueError("Cannot partition an empty DataFrame.")

    required = {"image_id", "lesion_id", "dx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    if df["image_id"].duplicated().any():
        raise ValueError("Input DataFrame contains duplicate image_id values.")

    if len(df) < num_clients * min_samples_per_client:
        raise ValueError(
            f"Total samples ({len(df)}) is less than num_clients * min_samples_per_client "
            f"({num_clients * min_samples_per_client})."
        )

    lesion_dx_nunique = df.groupby("lesion_id")["dx"].nunique()
    if (lesion_dx_nunique > 1).any():
        raise ValueError("Found lesions with multiple diagnoses; cannot preserve label integrity.")

    lesion_groups = df.groupby("lesion_id", sort=True)
    lesion_dx: dict[str, str] = {}
    lesion_sizes: dict[str, int] = {}
    class_to_lesions: dict[str, list[str]] = {}

    for lid, group in lesion_groups:
        lid_str = str(lid)
        dx = str(group["dx"].iloc[0])
        lesion_dx[lid_str] = dx
        lesion_sizes[lid_str] = len(group)
        class_to_lesions.setdefault(dx, []).append(lid_str)

    rng = np.random.default_rng(seed)
    client_lesions: dict[int, list[str]] = {cid: [] for cid in range(num_clients)}

    class_order = (
        list(class_names) if class_names is not None else sorted(class_to_lesions.keys())
    )
    for cls_name in sorted(class_to_lesions.keys()):
        lids = list(class_to_lesions[cls_name])
        rng.shuffle(lids)
        proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
        counts = _allocate_counts(len(lids), proportions)

        cursor = 0
        for cid in range(num_clients):
            take = int(counts[cid])
            if take > 0:
                client_lesions[cid].extend(lids[cursor : cursor + take])
                cursor += take

    if min_samples_per_client > 0:
        _repair_minimum_client_sizes(
            client_lesions=client_lesions,
            lesion_dx=lesion_dx,
            lesion_sizes=lesion_sizes,
            min_samples_per_client=min_samples_per_client,
            rng=rng,
        )

    # Map lesion assignments back to DataFrame rows deterministically.
    lesion_to_client: dict[str, int] = {}
    for cid, lids in client_lesions.items():
        for lid in lids:
            lesion_to_client[lid] = cid

    assigned_clients = df["lesion_id"].astype(str).map(lesion_to_client)
    client_manifests: dict[int, pd.DataFrame] = {}
    for cid in range(num_clients):
        cdf = df[assigned_clients == cid].copy().reset_index(drop=True)
        client_manifests[cid] = cdf

    validate_partitions(
        source_df=df,
        client_manifests=client_manifests,
        min_samples_per_client=min_samples_per_client,
    )

    client_image_counts = {cid: len(cdf) for cid, cdf in client_manifests.items()}
    client_lesion_counts = {
        cid: int(cdf["lesion_id"].nunique()) for cid, cdf in client_manifests.items()
    }
    client_class_counts: dict[int, dict[str, int]] = {}
    for cid, cdf in client_manifests.items():
        raw_counts = cdf["dx"].value_counts().to_dict()
        client_class_counts[cid] = {c: int(raw_counts.get(c, 0)) for c in class_order}

    counts_arr = np.array(list(client_image_counts.values()), dtype=np.float64)
    stats = PartitionStats(
        num_clients=num_clients,
        alpha=alpha,
        seed=seed,
        min_samples_per_client=min_samples_per_client,
        total_images=len(df),
        total_lesions=int(df["lesion_id"].nunique()),
        client_image_counts=client_image_counts,
        client_lesion_counts=client_lesion_counts,
        client_class_counts=client_class_counts,
        min_images=int(counts_arr.min()),
        max_images=int(counts_arr.max()),
        mean_images=float(counts_arr.mean()),
        std_images=float(counts_arr.std()),
    )

    return PartitionResult(client_manifests=client_manifests, stats=stats)


def format_partition_report(result: PartitionResult) -> str:
    """Format a readable summary of per-client sample counts and class distributions."""
    s = result.stats
    lines = [
        "========== DIRICHLET LESION-GROUPED PARTITION SUMMARY ==========",
        f"Clients: {s.num_clients} | alpha={s.alpha} | seed={s.seed} | "
        f"min_samples={s.min_samples_per_client}",
        f"Total images: {s.total_images} | Total lesions: {s.total_lesions}",
        f"Client size (images): min={s.min_images}, max={s.max_images}, "
        f"mean={s.mean_images:.1f}, std={s.std_images:.1f}",
        "",
    ]
    for cid in range(s.num_clients):
        cls_summary = " ".join(f"{c}:{n}" for c, n in s.client_class_counts[cid].items())
        lines.append(
            f"  Client {cid:02d} | imgs={s.client_image_counts[cid]:4d} | "
            f"lesions={s.client_lesion_counts[cid]:4d} | {cls_summary}"
        )
    return "\n".join(lines)


def save_client_manifests(
    result: PartitionResult,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[int, Path]:
    """Save per-client CSV manifests to output_dir with overwrite protection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {cid: output_dir / f"client_{cid:02d}.csv" for cid in result.client_manifests}

    if not overwrite:
        existing = [str(path) for path in targets.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing client manifests without overwrite=True."
            )

    for cid, cdf in result.client_manifests.items():
        cdf.to_csv(targets[cid], index=False)
    return targets
