"""Centralized pathlib.Path configuration for HAT-FL project and external storage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = Path(r"D:\bakia\datasets")
DEFAULT_MNIST_ROOT = Path(r"D:\bakia\datasets\MNIST")
DEFAULT_EXPERIMENT_ROOT = Path(r"D:\bakia\experiments\HAT-FL")
DEFAULT_CHECKPOINT_ROOT = Path(r"D:\bakia\checkpoints\HAT-FL")


@dataclass(frozen=True)
class ProjectPaths:
    """Immutable container of resolved project and external directory paths."""

    project_root: Path
    data_root: Path
    experiment_root: Path
    checkpoint_root: Path
    mnist_root: Path = DEFAULT_MNIST_ROOT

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
    def experiment_logs_dir(self) -> Path:
        return self.experiment_root / "logs"

    @property
    def experiment_runs_dir(self) -> Path:
        return self.experiment_root / "runs"

    @property
    def experiment_reports_dir(self) -> Path:
        return self.experiment_root / "reports"

    @property
    def mnist_raw_dir(self) -> Path:
        """Resolve raw TorchVision MNIST IDX directory without moving downloaded files."""
        nested = self.mnist_root / "MNIST" / "raw"
        direct = self.mnist_root / "raw"
        if nested.is_dir():
            return nested
        return direct

    @property
    def mnist_processed_dir(self) -> Path:
        return self.mnist_root / "processed"

    @property
    def mnist_splits_dir(self) -> Path:
        return self.mnist_root / "splits"

    @property
    def mnist_clients_dir(self) -> Path:
        return self.mnist_root / "clients"

    @property
    def experiment_mnist_dir(self) -> Path:
        return self.experiment_root / "mnist"

    @property
    def experiment_mnist_runs_dir(self) -> Path:
        return self.experiment_mnist_dir / "runs"

    @property
    def experiment_mnist_attack_gen_dir(self) -> Path:
        return self.experiment_mnist_dir / "attack_generalization"

    @property
    def experiment_mnist_eval_dir(self) -> Path:
        return self.experiment_mnist_dir / "evaluation"

    @property
    def checkpoint_mnist_dir(self) -> Path:
        return self.checkpoint_root / "mnist"

    @property
    def checkpoint_mnist_attack_gen_dir(self) -> Path:
        return self.checkpoint_mnist_dir / "attack_generalization"

    @property
    def experiment_mnist_m3_six_attacks_dir(self) -> Path:
        return self.experiment_mnist_dir / "m3_six_attacks"

    @property
    def experiment_mnist_m3_evidence_dir(self) -> Path:
        return self.experiment_mnist_dir / "m3_attack_evidence"

    @property
    def checkpoint_mnist_m3_six_attacks_dir(self) -> Path:
        return self.checkpoint_mnist_dir / "m3_six_attacks"

    def external_roots_exist(self) -> dict[str, bool]:
        """Return existence status of external storage directories without modifying disk."""
        return {
            "data_root": self.data_root.exists(),
            "mnist_root": self.mnist_root.exists(),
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
            "mnist_root": _outside(self.mnist_root),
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
        mnist_root=_resolve_env_path("HATFL_MNIST_ROOT", DEFAULT_MNIST_ROOT),
    )
