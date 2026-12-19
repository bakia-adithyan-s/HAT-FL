"""Unit tests for authoritative MNIST config resolution and partition mismatch guards."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hatfl.attacks.data_poisoning import select_poison_indices
from hatfl.attacks.six_attacks import resolve_m3_condition
from hatfl.utils.config import load_config
from hatfl.utils.experiment_config import (
    ConfigConsistencyError,
    resolve_effective_federated_config,
    resolve_effective_m3_six_attacks_config,
    validate_malicious_client_ids,
    validate_prepared_mnist_partition,
    validate_target_class,
)
from hatfl.utils.paths import get_paths


def _make_synthetic_partition(
    tmp_path: Path,
    *,
    num_clients: int = 20,
    alpha: float = 0.5,
    seed: int = 42,
    samples_per_client: int = 12,
    duplicate_across_clients: bool = False,
) -> tuple[Path, Path]:
    cdir = tmp_path / "clients"
    sdir = tmp_path / "splits"
    cdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, object]] = []
    client_counts: dict[str, int] = {}
    idx = 0
    for cid in range(num_clients):
        rows: list[dict[str, object]] = []
        for j in range(samples_per_client):
            is_dup = duplicate_across_clients and cid == 1 and j == 0
            sid = f"mnist_train_{0 if is_dup else idx:05d}"
            label = j % 10
            rec = {"sample_id": sid, "sample_idx": idx, "label": label, "label_str": str(label)}
            rows.append(rec)
            if not (duplicate_across_clients and cid == 1 and j == 0):
                train_rows.append(rec)
            idx += 1
        pd.DataFrame(rows).to_csv(cdir / f"client_{cid:02d}.csv", index=False)
        client_counts[str(cid)] = len(rows)

    summary = {
        "num_clients": num_clients,
        "alpha": alpha,
        "seed": seed,
        "min_samples_per_client": 10,
        "total_samples": sum(client_counts.values()),
        "client_sample_counts": client_counts,
    }
    (cdir / "partition_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    train_csv = sdir / "train.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)
    return cdir, train_csv


def test_matching_20_client_partition_passes(tmp_path: Path) -> None:
    cdir, train_csv = _make_synthetic_partition(tmp_path, num_clients=20, alpha=0.5, seed=42)
    rep = validate_prepared_mnist_partition(
        expected_num_clients=20,
        expected_alpha=0.5,
        expected_seed=42,
        expected_min_samples=10,
        clients_dir=cdir,
        train_split_path=train_csv,
        expected_class_names=[str(i) for i in range(10)],
    )
    assert rep.num_clients == 20
    assert rep.duplicate_samples == 0
    assert rep.total_samples == 240


def test_mismatched_client_count_fails_before_fl(tmp_path: Path) -> None:
    cdir, train_csv = _make_synthetic_partition(tmp_path, num_clients=10, alpha=0.5, seed=42)
    with pytest.raises(ConfigConsistencyError, match="requests 20 clients.*contains 10 clients"):
        validate_prepared_mnist_partition(
            expected_num_clients=20,
            expected_alpha=0.5,
            expected_seed=42,
            clients_dir=cdir,
            train_split_path=train_csv,
        )


def test_invalid_and_duplicate_malicious_ids_fail() -> None:
    with pytest.raises(ConfigConsistencyError, match="out of range"):
        validate_malicious_client_ids([0, 1, 20], num_clients=20)
    with pytest.raises(ConfigConsistencyError, match="Duplicate malicious_client_ids"):
        validate_malicious_client_ids([0, 1, 1], num_clients=20)


def test_duplicate_sample_across_clients_fails(tmp_path: Path) -> None:
    cdir, train_csv = _make_synthetic_partition(
        tmp_path, num_clients=4, duplicate_across_clients=True
    )
    with pytest.raises(ConfigConsistencyError, match="Cross-client sample leakage"):
        validate_prepared_mnist_partition(
            expected_num_clients=4,
            expected_alpha=0.5,
            expected_seed=42,
            clients_dir=cdir,
            train_split_path=train_csv,
        )


def test_partition_seed_and_alpha_mismatch_fail(tmp_path: Path) -> None:
    cdir, train_csv = _make_synthetic_partition(tmp_path, num_clients=5, alpha=0.3, seed=99)
    with pytest.raises(ConfigConsistencyError, match="dirichlet_alpha=0.5.*alpha=0.3"):
        validate_prepared_mnist_partition(
            expected_num_clients=5,
            expected_alpha=0.5,
            expected_seed=99,
            clients_dir=cdir,
            train_split_path=train_csv,
        )
    with pytest.raises(ConfigConsistencyError, match="partition_seed=42.*seed=99"):
        validate_prepared_mnist_partition(
            expected_num_clients=5,
            expected_alpha=0.3,
            expected_seed=42,
            clients_dir=cdir,
            train_split_path=train_csv,
        )


def test_invalid_target_class_fails() -> None:
    with pytest.raises(ConfigConsistencyError, match="Invalid target_class"):
        validate_target_class("mel", [str(i) for i in range(10)])


def test_changing_authoritative_client_count_propagates_to_m3() -> None:
    ds_cfg = load_config("mnist_dataset")
    mdl_cfg = load_config("mnist_model")
    fed_cfg = load_config("mnist_federated")
    m3_raw = load_config("mnist_m3_six_attacks")

    ds_cfg["partitioning"]["num_clients"] = 12
    merged = resolve_effective_m3_six_attacks_config(
        raw_m3_cfg=m3_raw,
        dataset_cfg=ds_cfg,
        model_cfg=mdl_cfg,
        federated_cfg=fed_cfg,
    )
    assert merged["common"]["num_clients"] == 12
    spec_j1 = resolve_m3_condition(merged, "J1")
    spec_a1 = resolve_m3_condition(merged, "A1")
    assert spec_j1.num_clients == 12
    assert spec_a1.num_clients == 12


def test_smoke_override_leaves_full_config_unchanged() -> None:
    m3_cfg = resolve_effective_m3_six_attacks_config()
    full_c1 = resolve_m3_condition(m3_cfg, "C1")
    smoke_j1 = resolve_m3_condition(
        m3_cfg,
        "J1",
        num_clients_override=m3_cfg["common"]["smoke_clients"],
        num_rounds_override=m3_cfg["common"]["smoke_rounds"],
        malicious_ids_override=[0],
    )
    assert smoke_j1.num_clients == 3
    assert smoke_j1.num_rounds == 2
    assert full_c1.num_clients == 20
    assert full_c1.num_rounds == 5


def test_duplicate_conflicting_key_rejected() -> None:
    ds_cfg = load_config("mnist_dataset")
    m3_raw = load_config("mnist_m3_six_attacks")
    m3_bad = yaml.safe_load(yaml.safe_dump(m3_raw))
    m3_bad["common"]["num_clients"] = 10
    with pytest.raises(ConfigConsistencyError, match="mnist_m3_six_attacks.common.num_clients"):
        resolve_effective_m3_six_attacks_config(raw_m3_cfg=m3_bad, dataset_cfg=ds_cfg)


def test_paired_a_j_share_identical_poison_selection_and_partition_metadata() -> None:
    m3_cfg = resolve_effective_m3_six_attacks_config()
    for i in range(1, 7):
        sa = resolve_m3_condition(m3_cfg, f"A{i}")
        sj = resolve_m3_condition(m3_cfg, f"J{i}")
        assert sa.partition_seed == sj.partition_seed
        assert sa.dirichlet_alpha == sj.dirichlet_alpha
        assert sa.malicious_client_ids == sj.malicious_client_ids
        assert sa.poison_rate == sj.poison_rate
        assert sa.model_update_scale == 1.0
        assert sj.model_update_scale == 2.0
    labels = [str(k % 10) for k in range(100)]
    p_a = select_poison_indices(
        100, 0.10, seed=42, labels=labels, target_class="0", poison_over_all_samples=False
    )
    p_j = select_poison_indices(
        100, 0.10, seed=42, labels=labels, target_class="0", poison_over_all_samples=False
    )
    assert p_a == p_j


def test_data_root_consistency_and_official_test_not_referenced() -> None:
    paths = get_paths()
    eff = resolve_effective_federated_config(paths=paths)
    assert eff["authoritative_num_clients"] == 20
    assert paths.mnist_clients_dir.is_relative_to(paths.mnist_root)
    assert paths.mnist_splits_dir.is_relative_to(paths.mnist_root)
    runner_src = Path("src/hatfl/federated/m3_six_attack_runner.py").read_text(encoding="utf-8")
    assert "official_test_images.npy" not in runner_src
    assert "official_test.csv" not in runner_src
