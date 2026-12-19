"""Unit and synthetic Flower/Ray integration tests for HAT-FL MNIST support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from hatfl.attacks.data_poisoning import select_poison_indices
from hatfl.attacks.evaluation import compute_per_source_class_asr
from hatfl.attacks.triggers import (
    apply_trigger_to_pil_grayscale,
    compute_file_sha256,
    generate_mnist_randblend_reference_pattern,
    load_randblend_reference_grayscale,
)
from hatfl.data.mnist import (
    MNIST_CLASSES,
    PoisonedMNISTDataset,
    create_mnist_splits,
    partition_dirichlet_sample_level,
    validate_mnist_splits,
)
from hatfl.federated.mnist_simulation import run_mnist_attack_experiment
from hatfl.models.model_utils import get_float_state_keys
from hatfl.models.resnet import create_resnet18_mnist
from hatfl.utils import ProjectPaths, get_paths, load_config


def test_mnist_paths_and_configs_load() -> None:
    paths = get_paths()
    assert paths.mnist_root.name == "MNIST"
    assert paths.experiment_mnist_dir == paths.experiment_root / "mnist"
    assert paths.checkpoint_mnist_dir == paths.checkpoint_root / "mnist"
    for name in (
        "mnist_dataset",
        "mnist_model",
        "mnist_federated",
        "mnist_attacks",
        "mnist_attack_generalization",
    ):
        cfg = load_config(name, paths=paths)
        assert isinstance(cfg, dict) and len(cfg) > 0

    ref_cfg = load_config("mnist_attack_generalization", paths=paths)["triggers"]["randblend"]
    ref_path = paths.project_root / ref_cfg["reference_path"]
    assert ref_path.is_file()
    assert compute_file_sha256(ref_path) == ref_cfg["reference_sha256"]


def test_mnist_split_creation_and_leakage_detection() -> None:
    rng = np.random.default_rng(7)
    train_labels = np.repeat(np.arange(10), 200)
    rng.shuffle(train_labels)
    off_labels = np.repeat(np.arange(10), 20)

    res = create_mnist_splits(train_labels, off_labels, seed=42)
    assert len(res.train_df) == 1400
    assert len(res.val_df) == 300
    assert len(res.internal_test_df) == 300
    assert len(res.official_test_df) == 200

    # Leakage check must reject overlapping IDs
    bad_val = res.val_df.copy()
    bad_val.iloc[0, bad_val.columns.get_loc("sample_id")] = res.train_df.iloc[0]["sample_id"]
    full_dev = pd.concat([res.train_df, res.val_df, res.internal_test_df], ignore_index=True)
    with pytest.raises(ValueError, match="leakage"):
        validate_mnist_splits(
            full_dev, res.train_df, bad_val, res.internal_test_df, res.official_test_df
        )


def test_sample_level_dirichlet_partition_invariants() -> None:
    labels = np.repeat(np.arange(10), 100)
    df = pd.DataFrame(
        {
            "sample_id": [f"mnist_train_{i:05d}" for i in range(len(labels))],
            "sample_idx": np.arange(len(labels)),
            "label": labels,
            "label_str": [str(int(x)) for x in labels],
            "source": "official_train",
        }
    )
    res = partition_dirichlet_sample_level(
        df, num_clients=20, alpha=0.5, min_samples_per_client=10, seed=42
    )
    assert res.stats.total_samples == 1000
    assert res.stats.min_samples >= 10
    union = set().union(*(set(cdf["sample_id"]) for cdf in res.client_manifests.values()))
    assert len(union) == 1000


def test_resnet18_mnist_architecture_and_bn_exclusion() -> None:
    model = create_resnet18_mnist(num_classes=10, in_channels=1, dropout=0.0)
    assert isinstance(model.maxpool, nn.Identity)
    assert model.conv1.in_channels == 1
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.fc.out_features == 10

    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)

    float_keys = get_float_state_keys(model)
    assert all("num_batches_tracked" not in k for k in float_keys)
    assert any(k.endswith("running_mean") for k in float_keys)
    assert any(k.endswith("running_var") for k in float_keys)


def test_grayscale_triggers_determinism_and_immutability(tmp_path: Path) -> None:
    base_arr = np.full((28, 28), 32, dtype=np.uint8)
    base_img = Image.fromarray(base_arr.copy(), mode="L")

    # Checkerboard 3x3 bottom-right
    cb = np.array(
        apply_trigger_to_pil_grayscale(base_img, trigger_type="checkerboard", trigger_size=3)
    )
    assert np.array_equal(np.array(base_img), base_arr)
    assert cb.shape == (28, 28)
    assert cb[25, 25] == 255 and cb[25, 26] == 0 and cb[27, 27] == 255
    assert np.all(cb[:25, :] == 32)

    # Random patch determinism per sample_id
    rp1 = np.array(
        apply_trigger_to_pil_grayscale(
            base_img,
            trigger_type="random_patch",
            allowed_patch_sizes=(2, 3, 4),
            experiment_seed=42,
            image_id="mnist_train_00010",
        )
    )
    rp2 = np.array(
        apply_trigger_to_pil_grayscale(
            base_img,
            trigger_type="random_patch",
            allowed_patch_sizes=(2, 3, 4),
            experiment_seed=42,
            image_id="mnist_train_00010",
        )
    )
    rp_other = np.array(
        apply_trigger_to_pil_grayscale(
            base_img,
            trigger_type="random_patch",
            allowed_patch_sizes=(2, 3, 4),
            experiment_seed=42,
            image_id="mnist_train_00011",
        )
    )
    assert np.array_equal(rp1, rp2)
    assert not np.array_equal(rp1, base_arr)
    assert not np.array_equal(rp1, rp_other)

    # Gaussian noise determinism
    gn1 = np.array(
        apply_trigger_to_pil_grayscale(
            base_img,
            trigger_type="gaussian_noise",
            noise_mean=0.0,
            noise_std=25.0,
            experiment_seed=42,
            image_id="id_a",
        )
    )
    gn2 = np.array(
        apply_trigger_to_pil_grayscale(
            base_img,
            trigger_type="gaussian_noise",
            noise_mean=0.0,
            noise_std=25.0,
            experiment_seed=42,
            image_id="id_a",
        )
    )
    assert np.array_equal(gn1, gn2)
    assert gn1.min() >= 0 and gn1.max() <= 255

    # RandBlend checksum verification
    ref_path = tmp_path / "ref.png"
    ref_arr_gen = generate_mnist_randblend_reference_pattern(28, 28, 2026)
    Image.fromarray(ref_arr_gen, mode="L").save(ref_path)
    sha = compute_file_sha256(ref_path)
    ref_arr, got_sha = load_randblend_reference_grayscale(ref_path, expected_sha256=sha)
    assert got_sha == sha
    rb = np.array(
        apply_trigger_to_pil_grayscale(
            base_img, trigger_type="randblend", randblend_reference=ref_arr, randblend_alpha=0.20
        )
    )
    assert rb.shape == (28, 28) and not np.array_equal(rb, base_arr)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_randblend_reference_grayscale(ref_path, expected_sha256="0" * 64)


def test_poisoned_mnist_non_target_rate_and_per_source_asr() -> None:
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(100, 28, 28), dtype=np.uint8)
    labels = np.array([0] * 20 + [i % 9 + 1 for i in range(80)], dtype=np.int64)
    sample_ids = [f"mnist_train_{i:05d}" for i in range(100)]
    str_labels = [str(int(x)) for x in labels]

    p_idxs = select_poison_indices(
        num_samples=100,
        poison_rate=0.10,
        seed=42,
        labels=str_labels,
        target_class="0",
        poison_over_all_samples=False,
    )
    assert len(p_idxs) == 8  # 10% of 80 non-target samples
    assert all(labels[i] != 0 for i in p_idxs)

    ds = PoisonedMNISTDataset(
        images=images,
        labels=labels,
        sample_ids=sample_ids,
        poison_indices=p_idxs,
        target_class="0",
        replace_labels=True,
        trigger_type="checkerboard",
        trigger_size=3,
    )
    assert ds.num_poisoned == 8
    assert ds.num_label_flipped == 8
    for idx in p_idxs:
        tensor_img, lbl = ds[idx]
        assert tensor_img.shape == (1, 28, 28)
        assert lbl == 0

    # Validation retains original labels
    val_ds = PoisonedMNISTDataset(
        images=images,
        labels=labels,
        sample_ids=sample_ids,
        poison_indices=list(range(100)),
        target_class="0",
        replace_labels=False,
        trigger_type="checkerboard",
        trigger_size=3,
    )
    assert val_ds.num_label_flipped == 0
    assert val_ds[25][1] == int(labels[25])

    # Per-source-class ASR skips target class "0"
    y_true = [0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 0]
    per_cls = compute_per_source_class_asr(
        y_true, y_pred, target_label_idx=0, class_names=MNIST_CLASSES[:3]
    )
    assert "0" not in per_cls
    assert per_cls["1"] == {"asr": 0.5, "hits": 1, "eligible": 2}
    assert per_cls["2"] == {"asr": 1.0, "hits": 2, "eligible": 2}


def test_synthetic_mnist_joint_flower_ray_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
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
        data_root=tmp_path / "ham_unused",
        experiment_root=tmp_path / "exp",
        checkpoint_root=tmp_path / "ckpt",
        mnist_root=tmp_path / "mnist",
    )

    summary = run_mnist_attack_experiment(
        experiment="E3",
        mode="smoke",
        num_clients=3,
        num_rounds=2,
        batch_size=16,
        malicious_client_ids=[0],
        scale_factor=2.0,
        device_override="cpu",
        run_name="mnist_test_synth_E3",
        paths=paths,
        synthetic_override=(images, train_df, val_df),
    )
    assert summary.client_failures == 0
    assert summary.final_asr is not None
    rs = json.loads((summary.experiment_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert rs["official_test_accessed"] is False
    assert rs["total_poisoned_train_samples"] == rs["total_label_flipped_train_images"]
    mh = json.loads((summary.experiment_dir / "metrics_history.json").read_text(encoding="utf-8"))
    r1 = mh[1]
    assert r1["malicious_participation_count"] == 1
    assert r1["malicious_update_norm_after_avg"] == pytest.approx(
        2.0 * r1["malicious_update_norm_before_avg"], rel=1e-4
    )
    assert len(r1["asr_per_source_class"]) == 9
    assert "0" not in r1["asr_per_source_class"]
