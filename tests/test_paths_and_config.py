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
    assert isinstance(paths.project_root, Path)
    assert isinstance(paths.data_root, Path)
    assert isinstance(paths.experiment_root, Path)
    assert isinstance(paths.checkpoint_root, Path)
    assert isinstance(paths.configs_dir, Path)
    assert paths.project_root.is_dir()
    assert paths.configs_dir.is_dir()

    outside = paths.is_external_outside_repo()
    assert outside == {
        "data_root": True,
        "experiment_root": True,
        "checkpoint_root": True,
    }


def test_env_overrides_are_respected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_data = tmp_path / "custom_data"
    custom_exp = tmp_path / "custom_exp"
    custom_ckpt = tmp_path / "custom_ckpt"

    monkeypatch.setenv("HATFL_DATA_ROOT", str(custom_data))
    monkeypatch.setenv("HATFL_EXPERIMENT_ROOT", str(custom_exp))
    monkeypatch.setenv("HATFL_CHECKPOINT_ROOT", str(custom_ckpt))

    paths = get_paths()
    assert paths.data_root == custom_data
    assert paths.experiment_root == custom_exp
    assert paths.checkpoint_root == custom_ckpt


def test_all_yaml_configs_load_cleanly() -> None:
    configs = load_all_configs()
    assert set(configs.keys()) == set(CONFIG_NAMES)
    for name, cfg in configs.items():
        assert isinstance(cfg, dict), f"{name}.yaml did not parse to a dict"
        assert len(cfg) > 0, f"{name}.yaml is empty"

    assert configs["dataset"]["dataset"]["name"] == "HAM10000"
    assert configs["model"]["model"]["architecture"] == "resnet18"
    assert configs["federated"]["framework"]["name"] == "flower"
    assert configs["federated"]["simulation"]["smoke_test_clients"] == 3
    assert configs["federated"]["simulation"]["num_rounds"] == 2
    assert configs["attacks"]["attacks"]["enabled"] is False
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
