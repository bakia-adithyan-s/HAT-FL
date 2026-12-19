"""Authoritative MNIST configuration resolution and prepared-partition validation.

Single source of truth hierarchy:
  - configs/mnist_dataset.yaml   : dataset geometry, split ratios, partitioning
                                   (num_clients, dirichlet_alpha, min_samples_per_client, seed)
  - configs/mnist_model.yaml     : model architecture & local training hyperparameters
  - configs/mnist_federated.yaml : Flower/Ray execution, smoke overrides, FL rounds & seed
  - configs/mnist_m3_six_attacks.yaml : attack parameters, triggers, and 18 condition definitions

Any duplicate key left in a downstream config is cross-checked strictly and raises
ConfigConsistencyError on disagreement rather than silently overriding or falling back.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hatfl.utils.config import load_config
from hatfl.utils.paths import ProjectPaths, get_paths


class ConfigConsistencyError(ValueError):
    """Raised when active YAML configs, CLI overrides, or prepared partitions disagree."""


@dataclass(frozen=True)
class PreparedPartitionReport:
    """Validated metadata summary of an on-disk prepared MNIST client partition."""

    clients_dir: Path
    num_clients: int
    alpha: float
    seed: int
    min_samples_per_client: int
    total_samples: int
    client_ids: tuple[int, ...]
    unique_samples: int
    duplicate_samples: int


def _assert_equal(label: str, expected: Any, actual: Any) -> None:
    if isinstance(expected, float) or isinstance(actual, float):
        if not math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-9):
            raise ConfigConsistencyError(
                f"Configuration mismatch for '{label}': expected {expected!r}, got {actual!r}."
            )
    elif expected != actual:
        raise ConfigConsistencyError(
            f"Configuration mismatch for '{label}': expected {expected!r}, got {actual!r}."
        )


def validate_malicious_client_ids(
    malicious_client_ids: Sequence[int],
    num_clients: int,
    *,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    """Validate malicious client IDs are unique, integer, and within [0, num_clients)."""
    if num_clients <= 0:
        raise ConfigConsistencyError(f"num_clients must be positive, got {num_clients}.")
    ids = [int(c) for c in malicious_client_ids]
    if not ids and not allow_empty:
        raise ConfigConsistencyError("malicious_client_ids cannot be empty for an attack run.")
    if len(ids) != len(set(ids)):
        raise ConfigConsistencyError(f"Duplicate malicious_client_ids detected: {ids}.")
    for cid in ids:
        if cid < 0 or cid >= num_clients:
            raise ConfigConsistencyError(
                f"Malicious client ID {cid} is out of range for num_clients={num_clients} "
                f"(valid range: 0..{num_clients - 1})."
            )
    return tuple(sorted(ids))


def validate_target_class(target_class: str, class_names: Sequence[str]) -> int:
    """Validate target_class belongs to class_names and return its label index."""
    cls_tuple = tuple(str(c) for c in class_names)
    tgt = str(target_class)
    if tgt not in cls_tuple:
        raise ConfigConsistencyError(
            f"Invalid target_class '{tgt}'. Valid classes: {list(cls_tuple)}."
        )
    return cls_tuple.index(tgt)


def validate_model_against_dataset(
    dataset_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
) -> None:
    """Cross-check dataset geometry against model input/output configuration."""
    ds = dataset_cfg["dataset"]
    mdl = model_cfg["model"]
    _assert_equal(
        "model.num_classes vs dataset.num_classes", int(ds["num_classes"]), int(mdl["num_classes"])
    )
    _assert_equal(
        "model.in_channels vs dataset.channels", int(ds["channels"]), int(mdl["in_channels"])
    )
    if int(ds["num_classes"]) != len(ds["class_names"]):
        raise ConfigConsistencyError(
            f"dataset.num_classes ({ds['num_classes']}) != len(dataset.class_names) "
            f"({len(ds['class_names'])})."
        )


def resolve_effective_federated_config(
    paths: ProjectPaths | None = None,
    *,
    num_clients_override: int | None = None,
) -> dict[str, Any]:
    """Return effective MNIST federated config inheriting client count from mnist_dataset.yaml."""
    resolved_paths = paths if paths is not None else get_paths()
    ds_cfg = load_config("mnist_dataset", paths=resolved_paths)
    mdl_cfg = load_config("mnist_model", paths=resolved_paths)
    fed_cfg = load_config("mnist_federated", paths=resolved_paths)

    validate_model_against_dataset(ds_cfg, mdl_cfg)

    part_cfg = ds_cfg["partitioning"]
    auth_clients = int(part_cfg["num_clients"])
    sim_cfg = dict(fed_cfg["simulation"])

    if "num_clients" in sim_cfg and sim_cfg["num_clients"] is not None:
        _assert_equal(
            "mnist_federated.simulation.num_clients vs mnist_dataset.partitioning.num_clients",
            auth_clients,
            int(sim_cfg["num_clients"]),
        )
    effective_clients = (
        int(num_clients_override) if num_clients_override is not None else auth_clients
    )
    if effective_clients <= 0:
        raise ConfigConsistencyError(f"Effective num_clients must be > 0, got {effective_clients}.")

    sim_cfg["num_clients"] = effective_clients
    return {
        "dataset": ds_cfg,
        "model": mdl_cfg,
        "federated": {**fed_cfg, "simulation": sim_cfg},
        "authoritative_num_clients": auth_clients,
        "effective_num_clients": effective_clients,
    }


def resolve_effective_m3_six_attacks_config(
    paths: ProjectPaths | None = None,
    *,
    raw_m3_cfg: Mapping[str, Any] | None = None,
    dataset_cfg: Mapping[str, Any] | None = None,
    model_cfg: Mapping[str, Any] | None = None,
    federated_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the merged, validated MNIST M3 six-attack config from authoritative YAML sources."""
    resolved_paths = paths if paths is not None else get_paths()
    ds_cfg = (
        dict(dataset_cfg)
        if dataset_cfg is not None
        else load_config("mnist_dataset", paths=resolved_paths)
    )
    mdl_cfg = (
        dict(model_cfg)
        if model_cfg is not None
        else load_config("mnist_model", paths=resolved_paths)
    )
    fed_cfg = (
        dict(federated_cfg)
        if federated_cfg is not None
        else load_config("mnist_federated", paths=resolved_paths)
    )
    m3_cfg = (
        dict(raw_m3_cfg)
        if raw_m3_cfg is not None
        else load_config("mnist_m3_six_attacks", paths=resolved_paths)
    )

    validate_model_against_dataset(ds_cfg, mdl_cfg)

    ds_info = ds_cfg["dataset"]
    part_cfg = ds_cfg["partitioning"]
    train_cfg = mdl_cfg["training"]
    sim_cfg = fed_cfg["simulation"]
    strat_cfg = fed_cfg["strategy"]
    raw_common = dict(m3_cfg.get("common", {}))

    if "num_clients" in sim_cfg and sim_cfg["num_clients"] is not None:
        _assert_equal(
            "mnist_federated.simulation.num_clients vs mnist_dataset.partitioning.num_clients",
            int(part_cfg["num_clients"]),
            int(sim_cfg["num_clients"]),
        )

    # Inherited authoritative mapping
    inherited: dict[str, Any] = {
        "dataset": str(ds_info["name"]),
        "image_size": int(ds_info["image_size"]),
        "channels": int(ds_info["channels"]),
        "num_classes": int(ds_info["num_classes"]),
        "class_names": [str(c) for c in ds_info["class_names"]],
        "num_clients": int(part_cfg["num_clients"]),
        "dirichlet_alpha": float(part_cfg["dirichlet_alpha"]),
        "min_samples_per_client": int(part_cfg["min_samples_per_client"]),
        "partition_seed": int(part_cfg["seed"]),
        "smoke_clients": int(sim_cfg["smoke_test_clients"]),
        "smoke_rounds": int(sim_cfg["num_rounds"]),
        "num_rounds": int(sim_cfg["full_rounds"]),
        "fl_seed": int(strat_cfg["seed"]),
        "local_epochs": int(train_cfg["local_epochs"]),
        "batch_size": int(train_cfg["batch_size"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg["weight_decay"]),
        "optimizer": str(train_cfg["optimizer"]),
    }

    # If a downstream config explicitly repeats an inherited field, reject any disagreement.
    for key, auth_val in inherited.items():
        if key in raw_common and raw_common[key] is not None:
            _assert_equal(f"mnist_m3_six_attacks.common.{key}", auth_val, raw_common[key])

    merged_common = {**raw_common, **inherited}
    validate_target_class(str(merged_common["target_class"]), merged_common["class_names"])
    validate_malicious_client_ids(
        merged_common["malicious_client_ids"],
        int(merged_common["num_clients"]),
    )

    return {
        **m3_cfg,
        "common": merged_common,
    }


def validate_prepared_mnist_partition(
    *,
    expected_num_clients: int,
    expected_alpha: float,
    expected_seed: int,
    expected_min_samples: int = 10,
    paths: ProjectPaths | None = None,
    clients_dir: Path | None = None,
    train_split_path: Path | None = None,
    expected_class_names: Sequence[str] | None = None,
) -> PreparedPartitionReport:
    """Strictly verify on-disk MNIST client partition manifests match active configuration."""
    resolved_paths = paths if paths is not None else get_paths()
    cdir = clients_dir if clients_dir is not None else resolved_paths.mnist_clients_dir
    train_csv = (
        train_split_path
        if train_split_path is not None
        else (resolved_paths.mnist_splits_dir / "train.csv")
    )

    if not cdir.is_dir():
        raise ConfigConsistencyError(
            f"Prepared MNIST client partition directory not found: {cdir}. "
            "Run `scripts/prepare_mnist.py --write` first."
        )
    summary_path = cdir / "partition_summary.json"
    if not summary_path.is_file():
        raise ConfigConsistencyError(
            f"Prepared MNIST partition_summary.json not found at {summary_path}. "
            "Regenerate the partition explicitly with `scripts/prepare_mnist.py --write --force`."
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual_clients = int(summary["num_clients"])
    if actual_clients != int(expected_num_clients):
        raise ConfigConsistencyError(
            f"Configuration requests {expected_num_clients} clients, but prepared MNIST partition "
            f"contains {actual_clients} clients. Regenerate the partition or select a compatible "
            "configuration."
        )

    actual_alpha = float(summary["alpha"])
    if not math.isclose(actual_alpha, float(expected_alpha), rel_tol=1e-9, abs_tol=1e-9):
        raise ConfigConsistencyError(
            f"Configuration requests dirichlet_alpha={expected_alpha}, but prepared MNIST "
            f"partition has alpha={actual_alpha}. Regenerate the partition or select a compatible "
            "configuration."
        )

    actual_seed = int(summary["seed"])
    if actual_seed != int(expected_seed):
        raise ConfigConsistencyError(
            f"Configuration requests partition_seed={expected_seed}, but prepared MNIST "
            f"partition has seed={actual_seed}. Regenerate the partition or select a compatible "
            "configuration."
        )

    actual_min = int(summary.get("min_samples_per_client", expected_min_samples))
    if actual_min < int(expected_min_samples):
        raise ConfigConsistencyError(
            f"Prepared MNIST partition min_samples_per_client={actual_min} is below configured "
            f"minimum {expected_min_samples}."
        )

    client_files = sorted(cdir.glob("client_*.csv"))
    if len(client_files) != actual_clients:
        raise ConfigConsistencyError(
            f"Prepared MNIST partition summary declares {actual_clients} clients, but found "
            f"{len(client_files)} client_*.csv files in {cdir}."
        )

    expected_ids = [f"client_{i:02d}.csv" for i in range(actual_clients)]
    actual_names = [p.name for p in client_files]
    if actual_names != expected_ids:
        raise ConfigConsistencyError(
            f"Prepared MNIST client manifest filenames mismatch: expected contiguous "
            f"client_00.csv..client_{actual_clients - 1:02d}.csv, got {actual_names}."
        )

    seen_ids: set[str] = set()
    duplicate_count = 0
    total_rows = 0
    for cid, cpath in enumerate(client_files):
        cdf = pd.read_csv(cpath)
        if "sample_id" not in cdf.columns or "label_str" not in cdf.columns:
            raise ConfigConsistencyError(
                f"Client manifest {cpath} missing required columns ('sample_id', 'label_str')."
            )
        sids = cdf["sample_id"].astype(str).tolist()
        if len(sids) != len(set(sids)):
            raise ConfigConsistencyError(f"Duplicate sample_id values found within {cpath}.")
        overlap = seen_ids.intersection(sids)
        if overlap:
            duplicate_count += len(overlap)
            raise ConfigConsistencyError(
                f"Cross-client sample leakage detected in {cpath}: {len(overlap)} overlapping IDs."
            )
        if len(sids) < int(expected_min_samples):
            raise ConfigConsistencyError(
                f"Client {cid} in {cpath} has {len(sids)} samples (< min {expected_min_samples})."
            )
        if expected_class_names is not None:
            valid_cls = {str(c) for c in expected_class_names}
            bad_cls = set(cdf["label_str"].astype(str).unique()) - valid_cls
            if bad_cls:
                raise ConfigConsistencyError(
                    f"Client manifest {cpath} contains unexpected labels: {sorted(bad_cls)}."
                )
        seen_ids.update(sids)
        total_rows += len(sids)

    if total_rows != int(summary["total_samples"]):
        raise ConfigConsistencyError(
            f"Prepared MNIST partition total_samples mismatch: summary={summary['total_samples']}, "
            f"manifests={total_rows}."
        )

    if train_csv.is_file():
        train_df = pd.read_csv(train_csv)
        train_ids = set(train_df["sample_id"].astype(str).tolist())
        if seen_ids != train_ids:
            missing = len(train_ids - seen_ids)
            extra = len(seen_ids - train_ids)
            raise ConfigConsistencyError(
                f"Prepared MNIST client manifests do not exactly match {train_csv}: "
                f"missing={missing}, extra={extra}."
            )

    return PreparedPartitionReport(
        clients_dir=cdir,
        num_clients=actual_clients,
        alpha=actual_alpha,
        seed=actual_seed,
        min_samples_per_client=actual_min,
        total_samples=total_rows,
        client_ids=tuple(range(actual_clients)),
        unique_samples=len(seen_ids),
        duplicate_samples=duplicate_count,
    )
