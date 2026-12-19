"""YAML configuration loading helpers for HAT-FL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from hatfl.utils.paths import ProjectPaths, get_paths

CONFIG_NAMES: tuple[str, ...] = (
    "mnist_dataset",
    "mnist_model",
    "mnist_federated",
    "mnist_attacks",
    "mnist_attack_generalization",
    "mnist_m3_six_attacks",
    "data_defense",
    "model_defense",
    "blockchain",
    "evaluation",
)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return its top-level mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {path}, got {type(data).__name__}")
    return data


def load_config(name: str, paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Load a named configuration from the project's configs directory."""
    resolved_paths = paths if paths is not None else get_paths()
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    return load_yaml(resolved_paths.configs_dir / filename)


def load_all_configs(paths: ProjectPaths | None = None) -> dict[str, dict[str, Any]]:
    """Load all standard HAT-FL YAML configuration files keyed by config name."""
    resolved_paths = paths if paths is not None else get_paths()
    return {name: load_config(name, paths=resolved_paths) for name in CONFIG_NAMES}
