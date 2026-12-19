"""MNIST dataset adapter, stratified splitting, sample-level Dirichlet, and poisoning."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms

from hatfl.attacks.triggers import (
    DEFAULT_GAUSSIAN_NOISE_MEAN,
    DEFAULT_GAUSSIAN_NOISE_STD,
    DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    DEFAULT_RANDBLEND_ALPHA,
    SUPPORTED_RANDOM_PATCH_POSITIONS,
    SUPPORTED_TRIGGER_POSITIONS,
    SUPPORTED_TRIGGER_TYPES,
    apply_trigger_to_pil_grayscale,
    load_randblend_reference_grayscale,
)
from hatfl.data.common import build_label_mapping
from hatfl.utils.paths import ProjectPaths, get_paths

MNIST_CLASSES: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
MNIST_MEAN: tuple[float, ...] = (0.1307,)
MNIST_STD: tuple[float, ...] = (0.3081,)
MNIST_IMAGE_SIZE: int = 28


def _read_idx_images(path: Path) -> np.ndarray:
    """Read an uncompressed TorchVision MNIST IDX3 image file into uint8 (N, H, W)."""
    if not path.is_file():
        raise FileNotFoundError(f"MNIST IDX image file not found: {path}")
    with path.open("rb") as handle:
        magic, num_images, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 magic number {magic} in {path} (expected 2051).")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    expected = num_images * rows * cols
    if raw.size != expected:
        raise ValueError(
            f"Image byte count mismatch in {path}: expected {expected}, got {raw.size}."
        )
    return raw.reshape(num_images, rows, cols).copy()


def _read_idx_labels(path: Path) -> np.ndarray:
    """Read an uncompressed TorchVision MNIST IDX1 label file into int64 (N,)."""
    if not path.is_file():
        raise FileNotFoundError(f"MNIST IDX label file not found: {path}")
    with path.open("rb") as handle:
        magic, num_labels = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 magic number {magic} in {path} (expected 2049).")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    if raw.size != num_labels:
        raise ValueError(
            f"Label byte count mismatch in {path}: expected {num_labels}, got {raw.size}."
        )
    return raw.astype(np.int64, copy=True)


def load_raw_mnist_idx(
    raw_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official MNIST train (60k) and official test (10k) from IDX files without download."""
    train_images = _read_idx_images(raw_dir / "train-images-idx3-ubyte")
    train_labels = _read_idx_labels(raw_dir / "train-labels-idx1-ubyte")
    test_images = _read_idx_images(raw_dir / "t10k-images-idx3-ubyte")
    test_labels = _read_idx_labels(raw_dir / "t10k-labels-idx1-ubyte")

    if len(train_images) != len(train_labels):
        raise ValueError("Train images and labels length mismatch.")
    if len(test_images) != len(test_labels):
        raise ValueError("Official test images and labels length mismatch.")
    return train_images, train_labels, test_images, test_labels


def build_mnist_train_transforms() -> transforms.Compose:
    """Native 28x28 grayscale normalization for MNIST training (no resize or digit-flipping)."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=MNIST_MEAN, std=MNIST_STD),
        ]
    )


def build_mnist_eval_transforms() -> transforms.Compose:
    """Deterministic native 28x28 grayscale normalization for MNIST evaluation."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=MNIST_MEAN, std=MNIST_STD),
        ]
    )


@dataclass(frozen=True)
class MNISTSplitSummary:
    """Summary statistics for a single MNIST split manifest."""

    name: str
    num_samples: int
    fraction_of_dev: float
    class_counts: dict[str, int]
    class_fractions: dict[str, float]


@dataclass(frozen=True)
class MNISTSplitResult:
    """Validated MNIST development splits (train/val/internal_test) + isolated official_test."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    internal_test_df: pd.DataFrame
    official_test_df: pd.DataFrame
    summaries: dict[str, MNISTSplitSummary]
    total_dev_samples: int
    total_official_test_samples: int


def _summarize_split(name: str, df: pd.DataFrame, denom: int) -> MNISTSplitSummary:
    counts = {cls: int((df["label_str"].astype(str) == cls).sum()) for cls in MNIST_CLASSES}
    n = len(df)
    fracs = {cls: (counts[cls] / n if n > 0 else 0.0) for cls in MNIST_CLASSES}
    return MNISTSplitSummary(
        name=name,
        num_samples=n,
        fraction_of_dev=n / denom if denom > 0 else 0.0,
        class_counts=counts,
        class_fractions=fracs,
    )


def validate_mnist_splits(
    full_dev_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    internal_test_df: pd.DataFrame,
    official_test_df: pd.DataFrame,
    target_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    ratio_tolerance: float = 0.005,
    class_tolerance: float = 0.005,
) -> None:
    """Validate zero leakage, exact coverage, class balance, and official test isolation."""
    dev_splits = {
        "train": train_df,
        "val": val_df,
        "internal_test": internal_test_df,
    }
    required_cols = {"sample_id", "sample_idx", "label", "label_str", "source"}
    for name, sdf in (*dev_splits.items(), ("official_test", official_test_df)):
        missing = required_cols - set(sdf.columns)
        if missing:
            raise ValueError(f"Split '{name}' missing columns: {sorted(missing)}")
        if sdf["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate sample_id in split '{name}'.")

    # Disjointness across all 4 manifests
    all_named = [*dev_splits.items(), ("official_test", official_test_df)]
    for i in range(len(all_named)):
        n1, d1 = all_named[i]
        ids1 = set(d1["sample_id"])
        for j in range(i + 1, len(all_named)):
            n2, d2 = all_named[j]
            overlap = ids1 & set(d2["sample_id"])
            if overlap:
                raise ValueError(
                    f"Sample ID leakage between '{n1}' and '{n2}': {len(overlap)} overlaps."
                )

    # Exact coverage of official train set
    expected_ids = set(full_dev_df["sample_id"])
    union_ids = set(train_df["sample_id"]) | set(val_df["sample_id"]) | set(
        internal_test_df["sample_id"]
    )
    if union_ids != expected_ids:
        raise ValueError(
            f"Dev split union mismatch: union={len(union_ids)}, expected={len(expected_ids)}."
        )

    # Official test source isolation
    if not (official_test_df["source"] == "official_test").all():
        raise ValueError("official_test manifest contains non-official_test records.")
    for name, sdf in dev_splits.items():
        if not (sdf["source"] == "official_train").all():
            raise ValueError(f"Dev split '{name}' contains non-official_train records.")

    # Ratio & class balance checks
    total_dev = len(full_dev_df)
    global_props = {
        cls: float((full_dev_df["label_str"].astype(str) == cls).mean()) for cls in MNIST_CLASSES
    }
    for (name, sdf), target_r in zip(dev_splits.items(), target_ratios, strict=True):
        actual_r = len(sdf) / total_dev
        if abs(actual_r - target_r) > ratio_tolerance:
            raise ValueError(
                f"Split '{name}' ratio {actual_r:.4f} deviates from target {target_r:.4f} "
                f"(tol={ratio_tolerance})."
            )
        for cls in MNIST_CLASSES:
            cls_prop = float((sdf["label_str"].astype(str) == cls).mean())
            if abs(cls_prop - global_props[cls]) > class_tolerance:
                raise ValueError(
                    f"Split '{name}' class '{cls}' proportion {cls_prop:.4f} deviates from "
                    f"global {global_props[cls]:.4f} (tol={class_tolerance})."
                )


def create_mnist_splits(
    train_labels: np.ndarray,
    official_test_labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> MNISTSplitResult:
    """Create stratified 70/15/15 split of official train and isolate official test."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1.0.")

    n_dev = len(train_labels)
    dev_df = pd.DataFrame(
        {
            "sample_id": [f"mnist_train_{i:05d}" for i in range(n_dev)],
            "sample_idx": np.arange(n_dev, dtype=np.int64),
            "label": train_labels.astype(np.int64),
            "label_str": [str(int(lbl)) for lbl in train_labels],
            "source": "official_train",
        }
    )

    n_off = len(official_test_labels)
    official_test_df = pd.DataFrame(
        {
            "sample_id": [f"mnist_official_test_{i:05d}" for i in range(n_off)],
            "sample_idx": np.arange(n_off, dtype=np.int64),
            "label": official_test_labels.astype(np.int64),
            "label_str": [str(int(lbl)) for lbl in official_test_labels],
            "source": "official_test",
        }
    )

    holdout_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(dev_df["sample_idx"], dev_df["label"]))

    holdout_df = dev_df.iloc[holdout_idx].reset_index(drop=True)
    test_share_of_holdout = test_ratio / holdout_ratio
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=test_share_of_holdout, random_state=seed
    )
    val_rel_idx, itest_rel_idx = next(sss2.split(holdout_df["sample_idx"], holdout_df["label"]))

    train_df = dev_df.iloc[train_idx].sort_values("sample_idx").reset_index(drop=True)
    val_df = holdout_df.iloc[val_rel_idx].sort_values("sample_idx").reset_index(drop=True)
    internal_test_df = (
        holdout_df.iloc[itest_rel_idx].sort_values("sample_idx").reset_index(drop=True)
    )

    validate_mnist_splits(
        full_dev_df=dev_df,
        train_df=train_df,
        val_df=val_df,
        internal_test_df=internal_test_df,
        official_test_df=official_test_df,
        target_ratios=(train_ratio, val_ratio, test_ratio),
    )

    summaries = {
        "train": _summarize_split("train", train_df, n_dev),
        "val": _summarize_split("val", val_df, n_dev),
        "internal_test": _summarize_split("internal_test", internal_test_df, n_dev),
        "official_test": _summarize_split("official_test", official_test_df, n_off),
    }

    return MNISTSplitResult(
        train_df=train_df,
        val_df=val_df,
        internal_test_df=internal_test_df,
        official_test_df=official_test_df,
        summaries=summaries,
        total_dev_samples=n_dev,
        total_official_test_samples=n_off,
    )


def save_mnist_processed_and_splits(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    official_test_images: np.ndarray,
    official_test_labels: np.ndarray,
    split_result: MNISTSplitResult,
    processed_dir: Path,
    splits_dir: Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Save processed numpy arrays and CSV split manifests cleanly without touching raw IDX."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    targets = {
        "train_images": processed_dir / "train_images.npy",
        "train_labels": processed_dir / "train_labels.npy",
        "official_test_images": processed_dir / "official_test_images.npy",
        "official_test_labels": processed_dir / "official_test_labels.npy",
        "train_csv": splits_dir / "train.csv",
        "val_csv": splits_dir / "val.csv",
        "internal_test_csv": splits_dir / "internal_test.csv",
        "official_test_csv": splits_dir / "official_test.csv",
    }
    if not overwrite:
        existing = [str(p) for p in targets.values() if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing MNIST artifacts without overwrite=True: {existing}"
            )

    np.save(targets["train_images"], train_images)
    np.save(targets["train_labels"], train_labels)
    np.save(targets["official_test_images"], official_test_images)
    np.save(targets["official_test_labels"], official_test_labels)

    split_result.train_df.to_csv(targets["train_csv"], index=False)
    split_result.val_df.to_csv(targets["val_csv"], index=False)
    split_result.internal_test_df.to_csv(targets["internal_test_csv"], index=False)
    split_result.official_test_df.to_csv(targets["official_test_csv"], index=False)
    return targets


@dataclass(frozen=True)
class SamplePartitionStats:
    """Summary statistics for sample-level Dirichlet federated client partitioning."""

    num_clients: int
    alpha: float
    seed: int
    min_samples_per_client: int
    total_samples: int
    client_sample_counts: dict[int, int]
    client_class_counts: dict[int, dict[str, int]]
    min_samples: int
    max_samples: int
    mean_samples: float
    std_samples: float


@dataclass(frozen=True)
class SamplePartitionResult:
    """Client manifests and partition statistics produced by sample-level Dirichlet."""

    client_manifests: dict[int, pd.DataFrame]
    stats: SamplePartitionStats


def _allocate_counts(total: int, proportions: np.ndarray) -> np.ndarray:
    raw = proportions * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for idx in order[:remainder]:
            counts[idx] += 1
    return counts


def _repair_min_client_samples(
    client_indices: dict[int, list[int]],
    labels_by_pos: dict[int, str],
    min_samples_per_client: int,
    rng: np.random.Generator,
) -> None:
    while True:
        under_min = [
            cid for cid, idxs in client_indices.items() if len(idxs) < min_samples_per_client
        ]
        if not under_min:
            break

        recipient = min(under_min, key=lambda cid: (len(client_indices[cid]), cid))
        donors = [
            cid
            for cid, idxs in client_indices.items()
            if cid != recipient and len(idxs) > min_samples_per_client
        ]
        if not donors:
            raise ValueError(
                "Unable to satisfy min_samples_per_client without shrinking a donor below minimum."
            )
        donor = max(donors, key=lambda cid: (len(client_indices[cid]), -cid))
        donor_idxs = client_indices[donor]
        buckets: dict[str, list[int]] = {}
        for pos in donor_idxs:
            buckets.setdefault(labels_by_pos[pos], []).append(pos)
        abundant_cls = max(buckets, key=lambda c: len(buckets[c]))
        chosen_pos = buckets[abundant_cls][int(rng.integers(0, len(buckets[abundant_cls])))]
        donor_idxs.remove(chosen_pos)
        client_indices[recipient].append(chosen_pos)


def validate_sample_partitions(
    source_df: pd.DataFrame,
    client_manifests: dict[int, pd.DataFrame],
    min_samples_per_client: int,
) -> None:
    """Validate disjointness, complete sample coverage, and minimum client sizes."""
    seen_ids: set[str] = set()
    total_rows = 0
    for cid, cdf in client_manifests.items():
        if len(cdf) < min_samples_per_client:
            raise ValueError(
                f"Client {cid} has {len(cdf)} samples (< min_samples_per_client="
                f"{min_samples_per_client})."
            )
        if cdf["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate sample_id inside client {cid}.")
        overlap = seen_ids & set(cdf["sample_id"])
        if overlap:
            raise ValueError(f"Client {cid} shares {len(overlap)} sample_ids with prior clients.")
        seen_ids.update(cdf["sample_id"])
        total_rows += len(cdf)

    expected = set(source_df["sample_id"])
    if seen_ids != expected or total_rows != len(source_df):
        raise ValueError(
            f"Partition coverage mismatch: assigned={total_rows} (unique={len(seen_ids)}), "
            f"expected={len(source_df)}."
        )


def partition_dirichlet_sample_level(
    df: pd.DataFrame,
    num_clients: int = 20,
    alpha: float = 0.5,
    min_samples_per_client: int = 10,
    seed: int = 42,
    class_names: Sequence[str] = MNIST_CLASSES,
) -> SamplePartitionResult:
    """Partition samples across clients via class-conditional Dirichlet sampling."""
    if num_clients <= 0:
        raise ValueError(f"num_clients must be positive, got {num_clients}.")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0.0, got {alpha}.")
    if len(df) < num_clients * min_samples_per_client:
        raise ValueError(
            f"Dataset size {len(df)} too small for {num_clients} clients with "
            f"min_samples_per_client={min_samples_per_client}."
        )

    reset_df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    client_positions: dict[int, list[int]] = {cid: [] for cid in range(num_clients)}
    labels_by_pos = {i: str(lbl) for i, lbl in enumerate(reset_df["label_str"].astype(str))}

    for cls_name in class_names:
        cls_positions = np.array(
            [i for i, lbl in labels_by_pos.items() if lbl == str(cls_name)], dtype=int
        )
        if cls_positions.size == 0:
            continue
        rng.shuffle(cls_positions)
        proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=float))
        counts = _allocate_counts(int(cls_positions.size), proportions)
        cursor = 0
        for cid, count in enumerate(counts):
            if count > 0:
                client_positions[cid].extend(int(p) for p in cls_positions[cursor : cursor + count])
                cursor += int(count)

    _repair_min_client_samples(
        client_indices=client_positions,
        labels_by_pos=labels_by_pos,
        min_samples_per_client=min_samples_per_client,
        rng=rng,
    )

    client_manifests: dict[int, pd.DataFrame] = {}
    client_sample_counts: dict[int, int] = {}
    client_class_counts: dict[int, dict[str, int]] = {}
    for cid in range(num_clients):
        pos_list = sorted(client_positions[cid])
        cdf = reset_df.iloc[pos_list].reset_index(drop=True)
        client_manifests[cid] = cdf
        client_sample_counts[cid] = len(cdf)
        client_class_counts[cid] = {
            str(c): int((cdf["label_str"].astype(str) == str(c)).sum()) for c in class_names
        }

    validate_sample_partitions(reset_df, client_manifests, min_samples_per_client)

    counts_arr = np.array(list(client_sample_counts.values()), dtype=float)
    stats = SamplePartitionStats(
        num_clients=num_clients,
        alpha=alpha,
        seed=seed,
        min_samples_per_client=min_samples_per_client,
        total_samples=len(reset_df),
        client_sample_counts=client_sample_counts,
        client_class_counts=client_class_counts,
        min_samples=int(counts_arr.min()),
        max_samples=int(counts_arr.max()),
        mean_samples=float(counts_arr.mean()),
        std_samples=float(counts_arr.std()),
    )
    return SamplePartitionResult(client_manifests=client_manifests, stats=stats)


def save_mnist_client_partitions(
    partition_result: SamplePartitionResult,
    clients_dir: Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Save per-client CSV manifests and partition_summary.json."""
    clients_dir.mkdir(parents=True, exist_ok=True)
    summary_path = clients_dir / "partition_summary.json"
    if not overwrite and (summary_path.exists() or any(clients_dir.glob("client_*.csv"))):
        raise FileExistsError(
            f"Refusing to overwrite existing MNIST client partitions in {clients_dir}."
        )

    if overwrite:
        expected_names = {f"client_{cid:02d}.csv" for cid in partition_result.client_manifests}
        for stale in clients_dir.glob("client_*.csv"):
            if stale.name not in expected_names:
                stale.unlink()

    saved: dict[str, Path] = {}
    for cid, cdf in partition_result.client_manifests.items():
        path = clients_dir / f"client_{cid:02d}.csv"
        cdf.to_csv(path, index=False)
        saved[f"client_{cid:02d}"] = path

    payload = {
        "num_clients": partition_result.stats.num_clients,
        "alpha": partition_result.stats.alpha,
        "seed": partition_result.stats.seed,
        "min_samples_per_client": partition_result.stats.min_samples_per_client,
        "total_samples": partition_result.stats.total_samples,
        "min_samples": partition_result.stats.min_samples,
        "max_samples": partition_result.stats.max_samples,
        "mean_samples": partition_result.stats.mean_samples,
        "std_samples": partition_result.stats.std_samples,
        "client_sample_counts": {
            str(k): v for k, v in partition_result.stats.client_sample_counts.items()
        },
        "client_class_counts": {
            str(k): v for k, v in partition_result.stats.client_class_counts.items()
        },
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    saved["summary"] = summary_path
    return saved


def load_mnist_split_dataframe(split: str, paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load train, val, internal_test, or official_test manifest CSV for MNIST."""
    normalized = split.strip().lower()
    if normalized not in {"train", "val", "internal_test", "official_test"}:
        raise ValueError(
            f"Unsupported MNIST split '{split}'. "
            "Expected 'train', 'val', 'internal_test', or 'official_test'."
        )
    resolved_paths = paths if paths is not None else get_paths()
    manifest_path = resolved_paths.mnist_splits_dir / f"{normalized}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"MNIST split manifest not found: {manifest_path}")
    return pd.read_csv(manifest_path)


def format_mnist_split_report(result: MNISTSplitResult) -> str:
    """Format a human-readable summary of MNIST splits."""
    lines = [
        "========== MNIST STRATIFIED SPLIT SUMMARY ==========",
        f"Development set (official train): {result.total_dev_samples} images",
        f"Isolated official test set      : {result.total_official_test_samples} images",
    ]
    for key in ("train", "val", "internal_test", "official_test"):
        s = result.summaries[key]
        pct = f"{s.fraction_of_dev * 100:.2f}%" if key != "official_test" else "100.00% isolated"
        cls_line = " | ".join(f"{c}:{s.class_counts[c]}" for c in MNIST_CLASSES)
        lines.append(f"\n[{key.upper()}] samples={s.num_samples} ({pct})\n  {cls_line}")
    lines.append("\nSample leakage across splits: NONE | Official test isolated: YES")
    return "\n".join(lines)


def format_mnist_partition_report(result: SamplePartitionResult) -> str:
    """Format a human-readable summary of sample-level Dirichlet client partitions."""
    s = result.stats
    lines = [
        "========== MNIST DIRICHLET PARTITION SUMMARY ==========",
        f"Clients: {s.num_clients} | alpha={s.alpha} | seed={s.seed} | "
        f"min_samples={s.min_samples_per_client}",
        f"Total samples: {s.total_samples}",
        f"Client size: min={s.min_samples}, max={s.max_samples}, "
        f"mean={s.mean_samples:.1f}, std={s.std_samples:.1f}\n",
    ]
    for cid in range(s.num_clients):
        cls_str = " ".join(f"{c}:{s.client_class_counts[cid][c]}" for c in MNIST_CLASSES)
        lines.append(f"  Client {cid:02d} | imgs={s.client_sample_counts[cid]:4d} | {cls_str}")
    return "\n".join(lines)


class MNISTDataset(Dataset[Any]):
    """In-memory PyTorch Dataset over uint8 (N, 28, 28) grayscale MNIST arrays."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        sample_ids: Sequence[str] | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        class_names: Sequence[str] = MNIST_CLASSES,
    ) -> None:
        if images.ndim != 3:
            raise ValueError(f"Expected (N, H, W) grayscale images, got shape {images.shape}.")
        if len(images) != len(labels):
            raise ValueError(f"Images ({len(images)}) and labels ({len(labels)}) mismatch.")
        self.images = images
        self.targets = [int(lbl) for lbl in labels]
        self.sample_ids = (
            [str(sid) for sid in sample_ids]
            if sample_ids is not None
            else [f"mnist_{i:05d}" for i in range(len(images))]
        )
        self.transform = transform if transform is not None else build_mnist_eval_transforms()
        self.class_names = tuple(class_names)
        self.class_to_idx, self.idx_to_class = build_label_mapping(self.class_names)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        pil_img = Image.fromarray(self.images[index], mode="L")
        tensor_img = self.transform(pil_img)
        return tensor_img, self.targets[index]


class PoisonedMNISTDataset(Dataset[Any]):
    """MNIST grayscale Dataset supporting pixel-space triggers and target label flipping."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        sample_ids: Sequence[str],
        class_names: Sequence[str] = MNIST_CLASSES,
        poison_indices: Sequence[int] = (),
        target_class: str | None = "0",
        replace_labels: bool = True,
        trigger_type: str = "checkerboard",
        trigger_size: int = 3,
        trigger_position: str = "bottom-right",
        trigger_seed: int = 42,
        allowed_patch_sizes: Sequence[int] = (2, 3, 4),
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
        if images.ndim != 3:
            raise ValueError(f"Expected (N, H, W) grayscale images, got shape {images.shape}.")
        if len(images) != len(labels) or len(images) != len(sample_ids):
            raise ValueError("images, labels, and sample_ids must have equal length.")

        self.images = images
        self.sample_ids = [str(sid) for sid in sample_ids]
        self.original_targets = [int(lbl) for lbl in labels]
        self.class_names = tuple(class_names)
        self.class_to_idx, self.idx_to_class = build_label_mapping(self.class_names)

        self.poison_indices: set[int] = {int(i) for i in poison_indices}
        for idx in self.poison_indices:
            if not 0 <= idx < len(self.images):
                raise IndexError(f"Poison index {idx} out of range for {len(self.images)} samples.")

        self.replace_labels = replace_labels
        self.target_class = target_class
        if target_class is not None:
            if target_class not in self.class_to_idx:
                raise ValueError(f"Invalid target_class '{target_class}' for {self.class_names}.")
            self.target_label_idx: int | None = self.class_to_idx[target_class]
        elif self.poison_indices and self.replace_labels:
            raise ValueError("target_class is required when replace_labels=True.")
        else:
            self.target_label_idx = None

        self.effective_targets = list(self.original_targets)
        self.num_label_flipped = 0
        if self.replace_labels and self.target_label_idx is not None:
            for idx in self.poison_indices:
                if self.effective_targets[idx] != self.target_label_idx:
                    self.num_label_flipped += 1
                self.effective_targets[idx] = self.target_label_idx

        t_type = trigger_type.strip().lower()
        if t_type not in SUPPORTED_TRIGGER_TYPES:
            raise ValueError(f"Unsupported trigger_type '{trigger_type}'.")
        img_size = (
            int(min(images.shape[1], images.shape[2])) if len(images) > 0 else MNIST_IMAGE_SIZE
        )

        if t_type == "checkerboard":
            if trigger_position.strip().lower() not in SUPPORTED_TRIGGER_POSITIONS:
                raise ValueError(f"Unsupported checkerboard position '{trigger_position}'.")
            if not 1 <= trigger_size <= img_size:
                raise ValueError(f"trigger_size {trigger_size} must be in [1, {img_size}].")
        elif t_type == "random_patch":
            if trigger_position.strip().lower() not in SUPPORTED_RANDOM_PATCH_POSITIONS:
                raise ValueError(f"Unsupported random_patch position '{trigger_position}'.")
            if not allowed_patch_sizes:
                raise ValueError("allowed_patch_sizes must be non-empty.")
            for p_size in allowed_patch_sizes:
                if not 1 <= int(p_size) <= img_size:
                    raise ValueError(f"Patch size {p_size} must be in [1, {img_size}].")
        elif t_type == "gaussian_noise":
            if noise_support.strip().lower() != "full_image":
                raise ValueError(f"Unsupported Gaussian noise support '{noise_support}'.")
            if not math.isfinite(noise_mean) or not math.isfinite(noise_std) or noise_std <= 0.0:
                raise ValueError("Gaussian noise mean must be finite and std > 0.0.")

        self._randblend_ref_arr: np.ndarray | None = None
        self.randblend_sha256 = randblend_sha256
        if t_type == "randblend":
            if not math.isfinite(randblend_alpha) or not 0.0 < randblend_alpha <= 1.0:
                raise ValueError(f"randblend_alpha must be in (0.0, 1.0], got {randblend_alpha}.")
            if randblend_reference_path is None:
                raise ValueError("randblend_reference_path is required for 'randblend'.")
            ref_path = Path(randblend_reference_path)
            if not ref_path.is_absolute():
                resolved_paths = paths if paths is not None else get_paths()
                ref_path = resolved_paths.project_root / ref_path
            self._randblend_ref_arr, verified_sha = load_randblend_reference_grayscale(
                ref_path, expected_sha256=randblend_sha256
            )
            self.randblend_sha256 = verified_sha

        self.trigger_type = t_type
        self.trigger_size = int(trigger_size)
        self.trigger_position = trigger_position.strip().lower()
        self.trigger_seed = int(trigger_seed)
        self.allowed_patch_sizes = tuple(int(s) for s in allowed_patch_sizes)
        self.noise_mean = float(noise_mean)
        self.noise_std = float(noise_std)
        self.noise_support = noise_support.strip().lower()
        self.randblend_alpha = float(randblend_alpha)
        self.trigger_light_value = int(trigger_light_value)
        self.trigger_dark_value = int(trigger_dark_value)
        self.tensor_transform = build_mnist_eval_transforms()

    @property
    def num_poisoned(self) -> int:
        return len(self.poison_indices)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        pil_img = Image.fromarray(self.images[index], mode="L")
        if index in self.poison_indices:
            pil_img = apply_trigger_to_pil_grayscale(
                pil_img,
                trigger_type=self.trigger_type,
                trigger_size=self.trigger_size,
                position=self.trigger_position,
                light_value=self.trigger_light_value,
                dark_value=self.trigger_dark_value,
                experiment_seed=self.trigger_seed,
                image_id=self.sample_ids[index],
                allowed_patch_sizes=self.allowed_patch_sizes,
                noise_mean=self.noise_mean,
                noise_std=self.noise_std,
                noise_support=self.noise_support,
                randblend_reference=self._randblend_ref_arr,
                randblend_alpha=self.randblend_alpha,
                randblend_sha256=self.randblend_sha256,
            )
        return self.tensor_transform(pil_img), self.effective_targets[index]
