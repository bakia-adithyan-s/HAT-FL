"""Prepare stratified 70/15/15 MNIST splits, isolated official test, and Dirichlet clients."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.data.mnist import (  # noqa: E402
    create_mnist_splits,
    format_mnist_partition_report,
    format_mnist_split_report,
    load_raw_mnist_idx,
    partition_dirichlet_sample_level,
    save_mnist_client_partitions,
    save_mnist_processed_and_splits,
)
from hatfl.utils import get_logger, get_paths, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare MNIST 70/15/15 dev splits, official test manifest, and FL clients.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "Write processed arrays, split CSVs, and client manifests to "
            "D:\\bakia\\datasets\\MNIST."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing processed/splits/clients artifacts when --write is set.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("hatfl.prepare_mnist")
    paths = get_paths()
    cfg = load_config("mnist_dataset", paths=paths)

    splits_cfg = cfg["splits"]
    part_cfg = cfg["partitioning"]
    class_names = tuple(str(c) for c in cfg["dataset"]["class_names"])

    logger.info("Loading official MNIST IDX files from %s (read-only)", paths.mnist_raw_dir)
    train_images, train_labels, off_test_images, off_test_labels = load_raw_mnist_idx(
        paths.mnist_raw_dir
    )
    logger.info(
        "Loaded official train=%s (%s), official test=%s (%s)",
        train_images.shape,
        train_images.dtype,
        off_test_images.shape,
        off_test_images.dtype,
    )

    split_result = create_mnist_splits(
        train_labels=train_labels,
        official_test_labels=off_test_labels,
        train_ratio=float(splits_cfg["train_ratio"]),
        val_ratio=float(splits_cfg["val_ratio"]),
        test_ratio=float(splits_cfg["internal_test_ratio"]),
        seed=int(splits_cfg["random_state"]),
    )
    print("\n" + format_mnist_split_report(split_result) + "\n")

    partition_result = partition_dirichlet_sample_level(
        df=split_result.train_df,
        num_clients=int(part_cfg["num_clients"]),
        alpha=float(part_cfg["dirichlet_alpha"]),
        min_samples_per_client=int(part_cfg["min_samples_per_client"]),
        seed=int(part_cfg["seed"]),
        class_names=class_names,
    )
    print(format_mnist_partition_report(partition_result) + "\n")

    if not args.write:
        logger.info("Dry-run complete. No MNIST artifacts were written.")
        return 0

    saved_splits = save_mnist_processed_and_splits(
        train_images=train_images,
        train_labels=train_labels,
        official_test_images=off_test_images,
        official_test_labels=off_test_labels,
        split_result=split_result,
        processed_dir=paths.mnist_processed_dir,
        splits_dir=paths.mnist_splits_dir,
        overwrite=args.force,
    )
    saved_clients = save_mnist_client_partitions(
        partition_result=partition_result,
        clients_dir=paths.mnist_clients_dir,
        overwrite=args.force,
    )
    logger.info(
        "Saved %d processed/split files and %d client partition files under %s",
        len(saved_splits),
        len(saved_clients),
        paths.mnist_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
