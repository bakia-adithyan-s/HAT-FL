"""Dataset loading, preprocessing, transforms, and non-IID partitioning (Milestone 1)."""

from hatfl.data.ham10000 import (
    CLASS_TO_IDX,
    HAM10000_CLASSES,
    IDX_TO_CLASS,
    HAM10000Dataset,
    build_label_mapping,
    create_dataloader,
    load_split_dataframe,
)
from hatfl.data.partitioner import (
    PartitionResult,
    PartitionStats,
    format_partition_report,
    partition_dirichlet_lesion_grouped,
    save_client_manifests,
    validate_partitions,
)
from hatfl.data.preprocessing import (
    SplitResult,
    SplitSummary,
    create_lesion_grouped_splits,
    format_split_report,
    load_and_validate_metadata,
    save_splits,
    validate_splits,
)
from hatfl.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transforms,
    build_train_transforms,
    get_transforms,
)

__all__ = [
    "CLASS_TO_IDX",
    "HAM10000Dataset",
    "HAM10000_CLASSES",
    "IDX_TO_CLASS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PartitionResult",
    "PartitionStats",
    "SplitResult",
    "SplitSummary",
    "build_eval_transforms",
    "build_label_mapping",
    "build_train_transforms",
    "create_dataloader",
    "create_lesion_grouped_splits",
    "format_partition_report",
    "format_split_report",
    "get_transforms",
    "load_and_validate_metadata",
    "load_split_dataframe",
    "partition_dirichlet_lesion_grouped",
    "save_client_manifests",
    "save_splits",
    "validate_partitions",
    "validate_splits",
]
