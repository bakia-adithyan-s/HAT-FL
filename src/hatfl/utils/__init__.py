"""Foundation utilities: centralized paths, YAML configs, logging, reproducibility, checkpoints."""

from hatfl.utils.checkpoint import load_checkpoint, save_checkpoint
from hatfl.utils.config import CONFIG_NAMES, load_all_configs, load_config, load_yaml
from hatfl.utils.experiment_config import (
    ConfigConsistencyError,
    PreparedPartitionReport,
    resolve_effective_federated_config,
    resolve_effective_m3_six_attacks_config,
    validate_malicious_client_ids,
    validate_model_against_dataset,
    validate_prepared_mnist_partition,
    validate_target_class,
)
from hatfl.utils.logging import get_logger
from hatfl.utils.paths import ProjectPaths, get_paths
from hatfl.utils.reproducibility import set_seed

__all__ = [
    "CONFIG_NAMES",
    "ConfigConsistencyError",
    "PreparedPartitionReport",
    "ProjectPaths",
    "get_logger",
    "get_paths",
    "load_all_configs",
    "load_checkpoint",
    "load_config",
    "load_yaml",
    "resolve_effective_federated_config",
    "resolve_effective_m3_six_attacks_config",
    "save_checkpoint",
    "set_seed",
    "validate_malicious_client_ids",
    "validate_model_against_dataset",
    "validate_prepared_mnist_partition",
    "validate_target_class",
]
