"""Read-only inspection CLI for MNIST splits, isolation checks, and Dirichlet partitions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.data.mnist import (  # noqa: E402
    MNIST_CLASSES,
    create_mnist_splits,
    format_mnist_partition_report,
    format_mnist_split_report,
    load_mnist_split_dataframe,
    load_raw_mnist_idx,
    partition_dirichlet_sample_level,
    validate_mnist_splits,
    validate_sample_partitions,
)
from hatfl.utils import get_logger, get_paths, load_config  # noqa: E402


def main() -> int:
    logger = get_logger("hatfl.inspect_mnist")
    paths = get_paths()
    cfg = load_config("mnist_dataset", paths=paths)
    splits_cfg = cfg["splits"]
    part_cfg = cfg["partitioning"]
    class_names = tuple(str(c) for c in cfg["dataset"]["class_names"])

    train_images, train_labels, off_images, off_labels = load_raw_mnist_idx(paths.mnist_raw_dir)
    logger.info(
        "Raw MNIST verified: train=%s, official_test=%s, train_counts=%s, off_counts=%s",
        train_images.shape,
        off_images.shape,
        {c: int((train_labels == int(c)).sum()) for c in MNIST_CLASSES},
        {c: int((off_labels == int(c)).sum()) for c in MNIST_CLASSES},
    )

    if paths.mnist_splits_dir.is_dir() and all(
        (paths.mnist_splits_dir / f"{n}.csv").is_file()
        for n in ("train", "val", "internal_test", "official_test")
    ):
        train_df = load_mnist_split_dataframe("train", paths=paths)
        val_df = load_mnist_split_dataframe("val", paths=paths)
        itest_df = load_mnist_split_dataframe("internal_test", paths=paths)
        otest_df = load_mnist_split_dataframe("official_test", paths=paths)
        dev_df = pd.concat([train_df, val_df, itest_df], ignore_index=True)
        validate_mnist_splits(dev_df, train_df, val_df, itest_df, otest_df)
        logger.info(
            "On-disk splits validated: train=%d, val=%d, internal_test=%d, "
            "official_test=%d (0 leakage)",
            len(train_df),
            len(val_df),
            len(itest_df),
            len(otest_df),
        )
        if paths.mnist_clients_dir.is_dir():
            cdfs = {
                i: pd.read_csv(paths.mnist_clients_dir / f"client_{i:02d}.csv")
                for i in range(int(part_cfg["num_clients"]))
            }
            validate_sample_partitions(train_df, cdfs, int(part_cfg["min_samples_per_client"]))
            logger.info(
                "On-disk %d-client manifests validated (0 sample overlap, exact coverage).",
                int(part_cfg["num_clients"]),
            )
    else:
        logger.info("On-disk split manifests not yet generated; computing read-only preview.")

    split_result = create_mnist_splits(
        train_labels=train_labels,
        official_test_labels=off_labels,
        train_ratio=float(splits_cfg["train_ratio"]),
        val_ratio=float(splits_cfg["val_ratio"]),
        test_ratio=float(splits_cfg["internal_test_ratio"]),
        seed=int(splits_cfg["random_state"]),
    )
    print("\n" + format_mnist_split_report(split_result) + "\n")
    part_result = partition_dirichlet_sample_level(
        df=split_result.train_df,
        num_clients=int(part_cfg["num_clients"]),
        alpha=float(part_cfg["dirichlet_alpha"]),
        min_samples_per_client=int(part_cfg["min_samples_per_client"]),
        seed=int(part_cfg["seed"]),
        class_names=class_names,
    )
    print(format_mnist_partition_report(part_result) + "\n")
    counts = np.array(list(part_result.stats.client_sample_counts.values()), dtype=float)
    m3_cfg = load_config("mnist_m3_six_attacks", paths=paths)
    mal_ids = [int(c) for c in m3_cfg["common"]["malicious_client_ids"]]
    valid_mal = [c for c in mal_ids if c in part_result.stats.client_sample_counts]
    if valid_mal:
        mal_total = sum(part_result.stats.client_sample_counts[i] for i in valid_mal)
        logger.info(
            "Malicious %s share: %d / %d (%.2f%%)",
            valid_mal,
            mal_total,
            int(counts.sum()),
            mal_total / counts.sum() * 100.0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
