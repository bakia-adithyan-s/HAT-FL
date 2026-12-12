"""Read-only inspection CLI for HAM10000 metadata, splits, and Dirichlet partitions."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.data.partitioner import (  # noqa: E402
    format_partition_report,
    partition_dirichlet_lesion_grouped,
)
from hatfl.data.preprocessing import (  # noqa: E402
    create_lesion_grouped_splits,
    format_split_report,
    load_and_validate_metadata,
)
from hatfl.utils import get_logger, get_paths, load_config  # noqa: E402


def main() -> int:
    logger = get_logger("hatfl.inspect_dataset")
    paths = get_paths()
    cfg = load_config("dataset", paths=paths)

    dataset_cfg = cfg["dataset"]
    splits_cfg = cfg["splits"]
    part_cfg = cfg["partitioning"]

    logger.info("Inspecting HAM10000 at %s (read-only)", paths.data_root)
    df = load_and_validate_metadata(
        metadata_path=paths.dataset_metadata_file,
        images_dir=paths.dataset_images_dir,
        expected_classes=dataset_cfg["class_names"],
        verify_images=True,
    )
    logger.info(
        "Validated %d metadata records, %d unique lesions, and all image files.",
        len(df),
        df["lesion_id"].nunique(),
    )

    if paths.dataset_splits_dir.is_dir():
        existing_files = [
            paths.dataset_splits_dir / f"{name}.csv" for name in ("train", "val", "test")
        ]
        if all(p.is_file() for p in existing_files):
            logger.info("Existing split manifests on disk (%s):", paths.dataset_splits_dir)
            for name, p in zip(("train", "val", "test"), existing_files, strict=True):
                sdf = pd.read_csv(p)
                logger.info(
                    "  %-5s: %5d images (%5.2f%%), %4d lesions",
                    name,
                    len(sdf),
                    len(sdf) / len(df) * 100.0,
                    sdf["lesion_id"].nunique(),
                )

    split_result = create_lesion_grouped_splits(
        df=df,
        n_splits=int(splits_cfg["n_splits"]),
        train_folds=int(splits_cfg["train_folds"]),
        val_folds=int(splits_cfg["val_folds"]),
        test_folds=int(splits_cfg["test_folds"]),
        random_state=int(splits_cfg["random_state"]),
        expected_classes=dataset_cfg["class_names"],
        ratio_tolerance=float(splits_cfg.get("ratio_tolerance", 0.02)),
        class_tolerance=float(splits_cfg.get("class_tolerance", 0.02)),
    )
    print("\n" + format_split_report(split_result) + "\n")

    partition_result = partition_dirichlet_lesion_grouped(
        df=split_result.train_df,
        num_clients=int(part_cfg["num_clients"]),
        alpha=float(part_cfg["dirichlet_alpha"]),
        min_samples_per_client=int(part_cfg["min_samples_per_client"]),
        seed=int(part_cfg["seed"]),
        class_names=dataset_cfg["class_names"],
    )
    print(format_partition_report(partition_result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
