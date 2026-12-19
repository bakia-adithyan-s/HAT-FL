"""Tests for centralized pathlib.Path configuration, YAML configs, and utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from hatfl.utils import (
    CONFIG_NAMES,
    ProjectPaths,
    get_logger,
    get_paths,
    load_all_configs,
    load_config,
    set_seed,
)


def test_project_paths_use_pathlib_and_stay_external() -> None:
    paths = get_paths()
    assert isinstance(paths, ProjectPaths)

    derived_paths = (
        paths.project_root,
        paths.data_root,
        paths.mnist_root,
        paths.experiment_root,
        paths.checkpoint_root,
        paths.configs_dir,
        paths.src_dir,
        paths.scripts_dir,
        paths.tests_dir,
        paths.docs_dir,
        paths.notebooks_dir,
        paths.mnist_raw_dir,
        paths.mnist_processed_dir,
        paths.mnist_splits_dir,
        paths.mnist_clients_dir,
        paths.experiment_logs_dir,
        paths.experiment_runs_dir,
        paths.experiment_reports_dir,
        paths.experiment_mnist_dir,
        paths.experiment_mnist_m3_six_attacks_dir,
        paths.experiment_mnist_m3_evidence_dir,
        paths.checkpoint_mnist_dir,
    )
    for p in derived_paths:
        assert isinstance(p, Path)

    assert paths.project_root.is_dir()
    assert paths.configs_dir.is_dir()
    assert paths.configs_dir == paths.project_root / "configs"
    assert paths.src_dir == paths.project_root / "src"

    outside = paths.is_external_outside_repo()
    assert outside == {
        "data_root": True,
        "mnist_root": True,
        "experiment_root": True,
        "checkpoint_root": True,
    }


def test_env_overrides_are_respected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_project = tmp_path / "custom_project"
    custom_data = tmp_path / "custom_data"
    custom_exp = tmp_path / "custom_exp"
    custom_ckpt = tmp_path / "custom_ckpt"

    monkeypatch.setenv("HATFL_PROJECT_ROOT", str(custom_project))
    monkeypatch.setenv("HATFL_DATA_ROOT", str(custom_data))
    monkeypatch.setenv("HATFL_EXPERIMENT_ROOT", str(custom_exp))
    monkeypatch.setenv("HATFL_CHECKPOINT_ROOT", str(custom_ckpt))

    paths = get_paths()
    assert paths.project_root == custom_project
    assert paths.configs_dir == custom_project / "configs"
    assert paths.src_dir == custom_project / "src"
    assert paths.data_root == custom_data
    assert paths.experiment_root == custom_exp
    assert paths.checkpoint_root == custom_ckpt


def test_dotenv_uses_override_false(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    dotenv_data = tmp_path / "from_dotenv_data"
    dotenv_exp = tmp_path / "from_dotenv_exp"
    preset_exp = tmp_path / "preset_env_exp"

    env_file.write_text(
        f"HATFL_DATA_ROOT={dotenv_data}\nHATFL_EXPERIMENT_ROOT={dotenv_exp}\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("HATFL_DATA_ROOT", raising=False)
    monkeypatch.setenv("HATFL_EXPERIMENT_ROOT", str(preset_exp))

    paths = get_paths(env_file=env_file)
    assert paths.data_root == dotenv_data
    assert paths.experiment_root == preset_exp


def test_is_external_outside_repo_detects_nested_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    paths = ProjectPaths(
        project_root=repo,
        data_root=repo / "datasets",
        experiment_root=tmp_path / "experiments",
        checkpoint_root=repo,
    )
    assert paths.is_external_outside_repo() == {
        "data_root": False,
        "mnist_root": True,
        "experiment_root": True,
        "checkpoint_root": False,
    }


def test_all_yaml_configs_load_cleanly() -> None:
    configs = load_all_configs()
    assert set(configs.keys()) == set(CONFIG_NAMES)
    for name, cfg in configs.items():
        assert isinstance(cfg, dict), f"{name}.yaml did not parse to a dict"
        assert len(cfg) > 0, f"{name}.yaml is empty"

    assert configs["mnist_dataset"]["dataset"]["name"] == "MNIST"
    assert configs["mnist_model"]["model"]["architecture"] == "resnet18_mnist"
    assert configs["mnist_federated"]["framework"]["name"] == "flower"
    assert configs["mnist_federated"]["simulation"]["smoke_test_clients"] == 3
    assert configs["mnist_federated"]["simulation"]["num_rounds"] == 2
    assert configs["mnist_m3_six_attacks"]["common"]["target_class"] == "0"
    assert configs["data_defense"]["data_defense"]["enabled"] is False
    assert configs["model_defense"]["model_defense"]["enabled"] is False
    assert configs["blockchain"]["blockchain"]["enabled"] is False


def test_load_single_config_missing_raises(tmp_path: Path) -> None:
    fake_paths = ProjectPaths(
        project_root=tmp_path,
        data_root=tmp_path / "d",
        experiment_root=tmp_path / "e",
        checkpoint_root=tmp_path / "c",
    )
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent", paths=fake_paths)


def test_logger_and_seed_helpers() -> None:
    logger = get_logger("hatfl.test")
    assert logger.name == "hatfl.test"
    set_seed(42, deterministic=False)
