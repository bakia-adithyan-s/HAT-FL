"""Prepare lesion-grouped 70/15/15 HAM10000 splits with safe dry-run default."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.data.preprocessing import (  # noqa: E402
    create_lesion_grouped_splits,
    format_split_report,
    load_and_validate_metadata,
    save_splits,
)
from hatfl.utils import get_logger, get_paths, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate lesion-grouped stratified 70/15/15 splits for HAM10000.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write split CSVs to disk. Without this flag, runs in safe dry-run mode.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing train.csv, val.csv, and test.csv when --write is set.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("hatfl.prepare_dataset")
    paths = get_paths()
    cfg = load_config("dataset", paths=paths)

    dataset_cfg = cfg["dataset"]
    splits_cfg = cfg["splits"]

    metadata_path = paths.dataset_metadata_file
    images_dir = paths.dataset_images_dir
    output_dir = paths.dataset_splits_dir

    logger.info("Loading and validating HAM10000 metadata from %s", metadata_path)
    df = load_and_validate_metadata(
        metadata_path=metadata_path,
        images_dir=images_dir,
        expected_classes=dataset_cfg["class_names"],
        verify_images=True,
    )

    result = create_lesion_grouped_splits(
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

    print("\n" + format_split_report(result) + "\n")

    if not args.write:
        logger.info("Dry-run complete. No split CSV files were written or modified.")
        return 0

    written = save_splits(result=result, output_dir=output_dir, overwrite=args.force)
    for split_name, split_path in written.items():
        logger.info("Saved %s split manifest to %s", split_name, split_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
