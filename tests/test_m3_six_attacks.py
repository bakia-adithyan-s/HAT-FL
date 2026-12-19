"""Tests for the redesigned 18-condition MNIST M3 six-attack suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hatfl.attacks.data_poisoning import select_poison_indices
from hatfl.attacks.six_attacks import (
    ALL_M3_CONDITIONS,
    SIX_ATTACK_FAMILIES,
    GrayscaleTriggerApplier,
    MNISTSixAttackDataset,
    apply_sig_to_array,
    apply_wanet_to_array,
    build_wanet_warping_grid,
    generate_sig_pattern,
    resolve_m3_condition,
)
from hatfl.attacks.triggers import compute_file_sha256
from hatfl.federated.m3_six_attack_runner import run_m3_six_attack_condition
from hatfl.utils import (
    ProjectPaths,
    get_paths,
    load_config,
    resolve_effective_m3_six_attacks_config,
)


def test_six_attack_yaml_all_18_conditions_and_pairing() -> None:
    paths = get_paths()
    raw = resolve_effective_m3_six_attacks_config(paths=paths)
    assert len(raw["conditions"]) == 18
    assert set(raw["conditions"].keys()) == set(ALL_M3_CONDITIONS)

    for idx, family in enumerate(SIX_ATTACK_FAMILIES, start=1):
        c_spec = resolve_m3_condition(raw, f"C{idx}", project_root=paths.project_root)
        a_spec = resolve_m3_condition(raw, f"A{idx}", project_root=paths.project_root)
        j_spec = resolve_m3_condition(raw, f"J{idx}", project_root=paths.project_root)
        assert c_spec.trigger_family == a_spec.trigger_family == j_spec.trigger_family == family
        assert c_spec.mode == "clean" and c_spec.malicious_client_ids == ()
        assert a_spec.mode == "data_only" and a_spec.model_update_scale == 1.0
        assert j_spec.mode == "joint" and j_spec.model_update_scale == 2.0
        # Data-only and joint must match identically on all data-poisoning settings
        assert a_spec.malicious_client_ids == j_spec.malicious_client_ids
        assert a_spec.poison_rate == j_spec.poison_rate
        assert a_spec.poison_over_all_samples is False and j_spec.poison_over_all_samples is False
        assert a_spec.attack_seed == j_spec.attack_seed
        assert a_spec.trigger_seed == j_spec.trigger_seed
        assert a_spec.trigger_params == j_spec.trigger_params


@pytest.mark.parametrize("family", SIX_ATTACK_FAMILIES)
def test_every_trigger_determinism_shape_range_and_immutability(family: str) -> None:
    paths = get_paths()
    raw = load_config("mnist_m3_six_attacks", paths=paths)
    params = dict(raw["triggers"][family])
    applier = GrayscaleTriggerApplier(
        trigger_family=family,
        trigger_params=params,
        trigger_seed=42,
        image_size=28,
        project_root=paths.project_root,
    )

    rng = np.random.default_rng(123)
    img = np.zeros((28, 28), dtype=np.uint8)
    img[6:22, 8:20] = rng.integers(80, 255, size=(16, 12), dtype=np.uint8)
    img_copy = img.copy()

    out1 = applier.apply_array(img, "mnist_val_00001")
    out2 = applier.apply_array(img, "mnist_val_00001")

    assert np.array_equal(img, img_copy)  # Input never mutated
    assert out1.shape == (28, 28) and out1.dtype == np.uint8
    assert out1.min() >= 0 and out1.max() <= 255
    assert np.array_equal(out1, out2)  # Deterministic
    assert not np.array_equal(out1, img)  # Actual perturbation applied


def test_wanet_grid_validity_and_sig_formula() -> None:
    grid = build_wanet_warping_grid(height=28, width=28, k=4, s=1.0, grid_rescale=1.0, seed=42)
    assert grid.shape == (1, 28, 28, 2)
    assert torch.isfinite(grid).all()
    assert float(grid.min()) >= -1.0 and float(grid.max()) <= 1.0
    grid2 = build_wanet_warping_grid(height=28, width=28, k=4, s=1.0, grid_rescale=1.0, seed=42)
    assert torch.equal(grid, grid2)

    img = np.full((28, 28), 100, dtype=np.uint8)
    img[10:18, 12:16] = 240
    warped = apply_wanet_to_array(img, grid, padding_mode="border")
    assert warped.shape == (28, 28) and not np.array_equal(warped, img)

    pat = generate_sig_pattern(
        28, 28, amplitude=20.0, frequency=6.0, phase=0.0, direction="horizontal"
    )
    assert pat.shape == (28, 28)
    assert float(np.abs(pat).max()) <= 20.0 + 1e-5
    # Verify horizontal sinusoid constant across rows
    assert np.allclose(pat[0, :], pat[-1, :])
    sig_img = apply_sig_to_array(np.full((28, 28), 128, dtype=np.uint8), pat)
    assert sig_img.min() >= 108 and sig_img.max() <= 148

    # Vertical direction and custom region
    v_pat = generate_sig_pattern(
        28, 28, amplitude=15.0, frequency=4.0, direction="vertical", region=[4, 20, 2, 26]
    )
    assert np.all(v_pat[:4, :] == 0.0) and np.all(v_pat[:, :2] == 0.0)
    assert np.any(v_pat[4:20, 2:26] != 0.0)


def test_randblend_reference_checksum_verified() -> None:
    paths = get_paths()
    raw = load_config("mnist_m3_six_attacks", paths=paths)
    rb = raw["triggers"]["randblend"]
    ref_path = paths.project_root / rb["reference_path"]
    assert ref_path.is_file()
    assert compute_file_sha256(ref_path) == rb["reference_sha256"]


def test_dataset_poison_counts_and_unselected_immutability() -> None:
    paths = get_paths()
    raw = load_config("mnist_m3_six_attacks", paths=paths)
    rng = np.random.default_rng(7)
    images = rng.integers(20, 220, size=(50, 28, 28), dtype=np.uint8)
    labels = np.array([0] * 10 + [(i % 9) + 1 for i in range(40)], dtype=np.int64)
    sample_ids = [f"mnist_train_{i:05d}" for i in range(50)]
    p_idxs = select_poison_indices(
        50,
        0.10,
        seed=42,
        labels=[str(int(x)) for x in labels],
        target_class="0",
        poison_over_all_samples=False,
    )
    assert len(p_idxs) == 4  # 10% of 40 non-target samples
    ds = MNISTSixAttackDataset(
        images=images,
        labels=labels,
        sample_ids=sample_ids,
        trigger_family="sig",
        trigger_params=raw["triggers"]["sig"],
        poison_indices=p_idxs,
        target_class="0",
        replace_labels=True,
        paths=paths,
    )
    clean_ds = MNISTSixAttackDataset(
        images=images,
        labels=labels,
        sample_ids=sample_ids,
        trigger_family="sig",
        trigger_params=raw["triggers"]["sig"],
        poison_indices=(),
        target_class="0",
        replace_labels=False,
        paths=paths,
    )
    assert ds.num_poisoned == 4 and ds.num_label_flipped == 4
    for i in range(50):
        t_img, y = ds[i]
        c_img, cy = clean_ds[i]
        if i in p_idxs:
            assert y == 0 and not torch.equal(t_img, c_img)
        else:
            assert y == cy and torch.equal(t_img, c_img)


def test_data_only_vs_joint_identical_poison_and_scaling_tensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    images = rng.integers(0, 256, size=(240, 28, 28), dtype=np.uint8)
    train_labels = np.repeat(np.arange(10), 18)
    val_labels = np.repeat(np.arange(10), 6)
    train_df = pd.DataFrame(
        {
            "sample_id": [f"mnist_train_{i:05d}" for i in range(180)],
            "sample_idx": np.arange(180),
            "label": train_labels,
            "label_str": [str(int(x)) for x in train_labels],
            "source": "official_train",
        }
    )
    val_df = pd.DataFrame(
        {
            "sample_id": [f"mnist_train_{180 + i:05d}" for i in range(60)],
            "sample_idx": np.arange(180, 240),
            "label": val_labels,
            "label_str": [str(int(x)) for x in val_labels],
            "source": "official_train",
        }
    )
    real_root = get_paths().project_root
    paths = ProjectPaths(
        project_root=real_root,
        data_root=tmp_path / "d",
        experiment_root=tmp_path / "exp",
        checkpoint_root=tmp_path / "ckpt",
        mnist_root=tmp_path / "mnist",
    )

    sum_a = run_m3_six_attack_condition(
        "A5", mode="smoke", num_clients_override=3, num_rounds_override=2,
        malicious_ids_override=[0], device_override="cpu", paths=paths,
        synthetic_override=(images, train_df, val_df),
    )
    sum_j = run_m3_six_attack_condition(
        "J5", mode="smoke", num_clients_override=3, num_rounds_override=2,
        malicious_ids_override=[0], device_override="cpu", paths=paths,
        synthetic_override=(images, train_df, val_df),
    )
    rsa = json.loads((sum_a.experiment_dir / "run_summary.json").read_text(encoding="utf-8"))
    rsj = json.loads((sum_j.experiment_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert rsa["official_test_accessed"] is False and rsj["official_test_accessed"] is False
    assert rsa["poison_indices_fingerprint"] == rsj["poison_indices_fingerprint"]
    assert rsa["total_poisoned_train_samples"] == rsj["total_poisoned_train_samples"]

    # Verify real captured before/after delta tensors for J5 WaNet
    sc_dir = paths.experiment_mnist_m3_six_attacks_dir / "smoke" / "_scaling" / "wanet"
    assert (sc_dir / "scaling_summary.csv").is_file()
    assert (sc_dir / "layer_norms.csv").is_file()
    b_t = torch.load(
        sc_dir / "update_before" / "round_01_client_00.pt", map_location="cpu", weights_only=True
    )
    a_t = torch.load(
        sc_dir / "update_after" / "round_01_client_00.pt", map_location="cpu", weights_only=True
    )
    assert a_t["total_l2_norm"] == pytest.approx(2.0 * b_t["total_l2_norm"], rel=1e-4)
    for k in b_t["deltas"]:
        assert torch.allclose(a_t["deltas"][k], 2.0 * b_t["deltas"][k], rtol=1e-4, atol=1e-5)
