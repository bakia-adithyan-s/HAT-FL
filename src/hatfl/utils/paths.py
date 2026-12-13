"""Centralized pathlib.Path configuration for HAT-FL project and external storage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = Path(r"D:\bakia\datasets\HAM10000")
DEFAULT_EXPERIMENT_ROOT = Path(r"D:\bakia\experiments\HAT-FL")
DEFAULT_CHECKPOINT_ROOT = Path(r"D:\bakia\checkpoints\HAT-FL")


@dataclass(frozen=True)
class ProjectPaths:
    """Immutable container of resolved project and external directory paths."""

    project_root: Path
    data_root: Path
    experiment_root: Path
    checkpoint_root: Path

    @property
    def configs_dir(self) -> Path:
        return self.project_root / "configs"

    @property
    def src_dir(self) -> Path:
        return self.project_root / "src"

    @property
    def scripts_dir(self) -> Path:
        return self.project_root / "scripts"

    @property
    def tests_dir(self) -> Path:
        return self.project_root / "tests"

    @property
    def docs_dir(self) -> Path:
        return self.project_root / "docs"

    @property
    def notebooks_dir(self) -> Path:
        return self.project_root / "notebooks"

    @property
    def dataset_images_dir(self) -> Path:
        return self.data_root / "extracted"

    @property
    def dataset_metadata_file(self) -> Path:
        return self.data_root / "HAM10000_metadata"

    @property
    def dataset_splits_dir(self) -> Path:
        return self.data_root / "splits"

    @property
    def experiment_logs_dir(self) -> Path:
        return self.experiment_root / "logs"

    @property
    def experiment_runs_dir(self) -> Path:
        return self.experiment_root / "runs"

    @property
    def experiment_reports_dir(self) -> Path:
        return self.experiment_root / "reports"

    @property
    def experiment_attack_generalization_dir(self) -> Path:
        return self.experiment_root / "attack_generalization"

    @property
    def checkpoint_attack_generalization_dir(self) -> Path:
        return self.checkpoint_root / "attack_generalization"

    def external_roots_exist(self) -> dict[str, bool]:
        """Return existence status of external storage directories without modifying disk."""
        return {
            "data_root": self.data_root.exists(),
            "experiment_root": self.experiment_root.exists(),
            "checkpoint_root": self.checkpoint_root.exists(),
        }

    def is_external_outside_repo(self) -> dict[str, bool]:
        """Verify that external roots do not reside inside the Git project directory."""
        repo = self.project_root.resolve()

        def _outside(target: Path) -> bool:
            resolved = target.resolve()
            return resolved != repo and repo not in resolved.parents

        return {
            "data_root": _outside(self.data_root),
            "experiment_root": _outside(self.experiment_root),
            "checkpoint_root": _outside(self.checkpoint_root),
        }


def _resolve_env_path(var_name: str, default: Path) -> Path:
    raw = os.getenv(var_name)
    if raw and raw.strip():
        return Path(raw.strip()).expanduser()
    return default


def get_paths(env_file: Path | None = None) -> ProjectPaths:
    """Load optional .env overrides and return resolved ProjectPaths using pathlib.Path."""
    dotenv_path = env_file if env_file is not None else DEFAULT_PROJECT_ROOT / ".env"
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    return ProjectPaths(
        project_root=_resolve_env_path("HATFL_PROJECT_ROOT", DEFAULT_PROJECT_ROOT),
        data_root=_resolve_env_path("HATFL_DATA_ROOT", DEFAULT_DATA_ROOT),
        experiment_root=_resolve_env_path("HATFL_EXPERIMENT_ROOT", DEFAULT_EXPERIMENT_ROOT),
        checkpoint_root=_resolve_env_path("HATFL_CHECKPOINT_ROOT", DEFAULT_CHECKPOINT_ROOT),
    )
