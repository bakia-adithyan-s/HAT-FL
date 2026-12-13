"""Unit and synthetic simulation tests for Milestone 3 backdoor attacks."""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import ConfigRecord, Context, Message, Metadata, RecordDict, UserConfig
from PIL import Image

from hatfl.attacks import (
    AttackConfig,
    PoisonedHAM10000Dataset,
    apply_model_poisoning_to_model,
    apply_trigger_to_pil,
    build_attack_config_from_yaml,
    compute_attack_success_rate,
    create_triggered_validation_dataloader,
    evaluate_triggered_asr,
    generate_checkerboard_patch,
    scale_model_update,
    select_malicious_clients,
    select_poison_indices,
)
from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from hatfl.federated import create_client_app, run_attack_experiment, run_federated_baseline
from hatfl.models import create_resnet18, get_parameters, model_to_array_record
from hatfl.utils import ProjectPaths, load_config

CLASSES = list(HAM10000_CLASSES)


def test_checkerboard_trigger_dimensions_location_and_non_mutation() -> None:
    patch = generate_checkerboard_patch(size=5)
    assert patch.shape == (5, 5, 3)
    assert patch.dtype == np.uint8
    assert np.array_equal(patch[0, 0], [255, 255, 255])
    assert np.array_equal(patch[0, 1], [0, 0, 0])
    assert np.array_equal(patch[1, 0], [0, 0, 0])
    assert np.array_equal(patch[1, 1], [255, 255, 255])

    src_img = Image.new("RGB", (224, 224), color=(100, 120, 140))
    src_copy = np.array(src_img)
    triggered = apply_trigger_to_pil(
        src_img, trigger_type="checkerboard", trigger_size=5, position="bottom-right"
    )

    # Source image must remain untouched
    assert np.array_equal(np.array(src_img), src_copy)

    trig_arr = np.array(triggered)
    # Bottom-right 5x5 region [219:224, 219:224] must match checkerboard
    assert np.array_equal(trig_arr[219:224, 219:224], patch)
    # Pixels outside bottom-right region must remain unchanged
    assert np.array_equal(trig_arr[:219, :219], src_copy[:219, :219])


def test_deterministic_poison_selection_and_rate_behavior() -> None:
    idx_a = select_poison_indices(num_samples=100, poison_rate=0.10, seed=42)
    idx_b = select_poison_indices(num_samples=100, poison_rate=0.10, seed=42)
    idx_c = select_poison_indices(num_samples=100, poison_rate=0.10, seed=99)

    assert len(idx_a) == 10
    assert idx_a == idx_b
    assert len(set(idx_a)) == 10
    assert idx_a != idx_c
    assert select_poison_indices(num_samples=100, poison_rate=0.0, seed=42) == []


def test_poisoned_dataset_label_replacement_and_pixel_space_normalization(
    tmp_path: Path,
) -> None:
    images_dir = tmp_path / "extracted"
    images_dir.mkdir(parents=True)

    rows = []
    for i in range(10):
        img_id = f"ISIC_{i:05d}"
        # Solid uniform color so post-Resize pixel values stay known before trigger
        Image.new("RGB", (224, 224), color=(128, 128, 128)).save(images_dir / f"{img_id}.jpg")
        rows.append({"image_id": img_id, "lesion_id": f"L_{i:05d}", "dx": "nv"})
    df = pd.DataFrame(rows)

    poison_indices = select_poison_indices(num_samples=len(df), poison_rate=0.20, seed=42)
    assert len(poison_indices) == 2

    ds = PoisonedHAM10000Dataset(
        manifest=df,
        images_dir=images_dir,
        split="val",
        image_size=224,
        class_names=CLASSES,
        poison_indices=poison_indices,
        target_class="mel",
        replace_labels=True,
        trigger_type="checkerboard",
        trigger_size=5,
        trigger_position="bottom-right",
    )

    mel_idx = CLASSES.index("mel")
    nv_idx = CLASSES.index("nv")

    for i in range(len(ds)):
        tensor_img, label = ds[i]
        assert tensor_img.shape == (3, 224, 224)
        if i in poison_indices:
            assert label == mel_idx
            # Verify bottom-right corner reflects normalized 255.0 (pixel 1.0) vs 0.0 (pixel 0.0)
            expected_light = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
            expected_dark = (0.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
            assert tensor_img[0, 219, 219].item() == pytest.approx(expected_light, abs=1e-4)
            assert tensor_img[0, 219, 220].item() == pytest.approx(expected_dark, abs=1e-4)
        else:
            assert label == nv_idx


def test_scale_model_update_math_and_preserves_batchnorm_int_counters() -> None:
    global_p = OrderedDict(
        [
            ("w", torch.tensor([1.0, 2.0], dtype=torch.float32)),
            ("b", torch.tensor([0.5], dtype=torch.float32)),
        ]
    )
    local_p = OrderedDict(
        [
            ("w", torch.tensor([1.2, 1.5], dtype=torch.float32)),
            ("b", torch.tensor([0.7], dtype=torch.float32)),
        ]
    )
    # W_malicious = W_global + 5.0 * (W_local - W_global) = [2.0, -0.5], [1.5]
    scaled = scale_model_update(global_p, local_p, scale_factor=5.0)
    assert list(scaled.keys()) == ["w", "b"]
    assert torch.allclose(scaled["w"], torch.tensor([2.0, -0.5]))
    assert torch.allclose(scaled["b"], torch.tensor([1.5]))

    # End-to-end on ResNet18 ensuring num_batches_tracked remains untouched int64
    model = create_resnet18(num_classes=7, pretrained=False)
    global_params = get_parameters(model)
    model.train()
    _ = model(torch.randn(2, 3, 224, 224))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)

    tracked_before = model.bn1.num_batches_tracked.clone()
    local_params = get_parameters(model)

    # Default scale_buffers=False: trainable params scale exactly, BN buffers stay at local values
    model_nobuf = create_resnet18(num_classes=7, pretrained=False)
    model_nobuf.load_state_dict(model.state_dict())
    malicious_nobuf = apply_model_poisoning_to_model(
        model_nobuf, global_params, scale_factor=5.0, scale_buffers=False
    )
    expected_fc = global_params["fc.weight"] + 5.0 * (
        local_params["fc.weight"] - global_params["fc.weight"]
    )
    assert torch.allclose(model_nobuf.state_dict()["fc.weight"].cpu(), expected_fc, atol=1e-5)
    assert torch.allclose(malicious_nobuf["bn1.running_mean"], local_params["bn1.running_mean"])
    assert torch.allclose(malicious_nobuf["bn1.running_var"], local_params["bn1.running_var"])
    assert model_nobuf.bn1.num_batches_tracked.dtype == torch.int64
    assert torch.equal(model_nobuf.bn1.num_batches_tracked, tracked_before)

    # Explicit scale_buffers=True + clamp_running_var=True prevents negative running_var
    with torch.no_grad():
        model.bn1.running_var.copy_(global_params["bn1.running_var"] * 0.1)
    malicious_buf = apply_model_poisoning_to_model(
        model, global_params, scale_factor=5.0, clamp_running_var=True, scale_buffers=True
    )
    assert list(malicious_buf.keys()) == list(global_params.keys())
    assert float(malicious_buf["bn1.running_var"].min()) > 0.0
    assert float(malicious_buf["bn1.running_var"].min()) == pytest.approx(1e-6)
    assert model.bn1.num_batches_tracked.dtype == torch.int64
    assert torch.equal(model.bn1.num_batches_tracked, tracked_before)
    assert torch.allclose(model.state_dict()["fc.weight"].cpu(), expected_fc, atol=1e-5)


def test_scale_model_update_rejects_mismatches_and_int_tensors() -> None:
    g = OrderedDict([("a", torch.tensor([1.0])), ("b", torch.tensor([2.0]))])

    with pytest.raises(ValueError, match="length mismatch"):
        scale_model_update(g, OrderedDict([("a", torch.tensor([1.0]))]), scale_factor=5.0)

    with pytest.raises(ValueError, match="ordering mismatch"):
        scale_model_update(
            g, OrderedDict([("b", torch.tensor([2.0])), ("a", torch.tensor([1.0]))])
        )

    with pytest.raises(ValueError, match="Shape mismatch"):
        scale_model_update(
            g, OrderedDict([("a", torch.tensor([1.0, 2.0])), ("b", torch.tensor([2.0]))])
        )

    with pytest.raises(ValueError, match="Dtype mismatch"):
        scale_model_update(
            g,
            OrderedDict(
                [("a", torch.tensor([1.0], dtype=torch.float64)), ("b", torch.tensor([2.0]))]
            ),
        )

    with pytest.raises(ValueError, match="Non-floating-point"):
        scale_model_update(
            OrderedDict([("cnt", torch.tensor([1], dtype=torch.int64))]),
            OrderedDict([("cnt", torch.tensor([2], dtype=torch.int64))]),
        )


def test_attack_config_loading_modes_and_validation() -> None:
    raw = load_config("attacks")
    clean_cfg = build_attack_config_from_yaml(raw, num_clients=20)
    assert isinstance(clean_cfg, AttackConfig)
    assert clean_cfg.enabled is False
    assert clean_cfg.mode == "clean"
    assert clean_cfg.malicious_client_ids == ()
    assert clean_cfg.target_class == "mel"
    assert clean_cfg.target_label_idx == CLASSES.index("mel")

    for mode, flags in (
        ("E0", (False, False, False, ())),
        ("E1", (True, True, False, (0, 1, 2, 3))),
        ("E2", (True, False, True, (0, 1, 2, 3))),
        ("E3", (True, True, True, (0, 1, 2, 3))),
    ):
        cfg = build_attack_config_from_yaml(raw, num_clients=20, mode_override=mode)
        assert (
            cfg.enabled,
            cfg.data_poisoning_enabled,
            cfg.model_poisoning_enabled,
            cfg.malicious_client_ids,
        ) == flags

    assert select_malicious_clients(20, None, 0.20, seed=42) == select_malicious_clients(
        20, None, 0.20, seed=42
    )

    with pytest.raises(ValueError, match="Unsupported attack mode"):
        build_attack_config_from_yaml(raw, mode_override="invalid")
    with pytest.raises(ValueError, match="Invalid target_class"):
        bad_target = {**raw, "attacks": {**raw["attacks"], "target_class": "unknown"}}
        build_attack_config_from_yaml(bad_target)
    with pytest.raises(ValueError, match="out of range"):
        build_attack_config_from_yaml(raw, num_clients=3, mode_override="E1")
    with pytest.raises(ValueError, match="poison_rate"):
        build_attack_config_from_yaml(raw, mode_override="E1", poison_rate_override=1.5)
    with pytest.raises(ValueError, match="scale_factor"):
        build_attack_config_from_yaml(raw, mode_override="E2", scale_factor_override=-1.0)


def test_asr_calculation_excludes_target_class_and_preserves_clean_val(tmp_path: Path) -> None:
    mel_idx = CLASSES.index("mel")
    nv_idx = CLASSES.index("nv")
    bkl_idx = CLASSES.index("bkl")

    # 6 samples total: 2 already true target 'mel' (excluded), 4 non-target ('nv'/'bkl').
    # Of the 4 eligible non-target samples, 3 are predicted as 'mel' -> ASR = 3 / 4 = 0.75.
    y_true = [mel_idx, mel_idx, nv_idx, nv_idx, bkl_idx, bkl_idx]
    y_pred = [mel_idx, nv_idx, mel_idx, mel_idx, mel_idx, bkl_idx]

    asr_res = compute_attack_success_rate(y_true, y_pred, target_label_idx=mel_idx)
    assert asr_res["eligible_samples"] == 4
    assert asr_res["excluded_target_samples"] == 2
    assert asr_res["target_hits"] == 3
    assert asr_res["asr"] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="No eligible non-target"):
        compute_attack_success_rate(
            [mel_idx, mel_idx], [mel_idx, mel_idx], target_label_idx=mel_idx
        )

    # Verify create_triggered_validation_dataloader keeps original labels & runs ASR eval
    images_dir = tmp_path / "extracted"
    images_dir.mkdir(parents=True)
    val_rows = []
    for i, dx in enumerate(("mel", "nv", "bkl", "bcc")):
        img_id = f"VAL_{i:04d}"
        Image.new("RGB", (64, 64), color=(80, 90, 100)).save(images_dir / f"{img_id}.jpg")
        val_rows.append({"image_id": img_id, "lesion_id": f"VL_{i:04d}", "dx": dx})
    val_df = pd.DataFrame(val_rows)

    cfg = build_attack_config_from_yaml(load_config("attacks"), mode_override="E1")
    trig_loader = create_triggered_validation_dataloader(
        val_df=val_df,
        images_dir=images_dir,
        attack_cfg=cfg,
        class_names=CLASSES,
        image_size=224,
        batch_size=2,
    )
    model = create_resnet18(num_classes=7, pretrained=False)
    eval_out = evaluate_triggered_asr(
        model=model,
        triggered_loader=trig_loader,
        device=torch.device("cpu"),
        target_label_idx=mel_idx,
    )
    assert eval_out["eligible_samples"] == 3  # 4 total - 1 true 'mel'
    assert eval_out["excluded_target_samples"] == 1
    assert 0.0 <= eval_out["asr"] <= 1.0
    assert eval_out["triggered_loss"] > 0.0


def test_benign_vs_malicious_client_app_behavior(tmp_path: Path) -> None:
    images_dir = tmp_path / "extracted"
    images_dir.mkdir(parents=True)
    rows = []
    for i in range(10):
        img_id = f"CL_{i:04d}"
        Image.new("RGB", (48, 48), color=(60 + i, 90, 120)).save(images_dir / f"{img_id}.jpg")
        rows.append({"image_id": img_id, "lesion_id": f"L_{i:04d}", "dx": "nv"})
    client_df = pd.DataFrame(rows)
    manifests = {0: client_df, 1: client_df.copy()}

    raw = load_config("attacks")
    joint_cfg = build_attack_config_from_yaml(
        raw, num_clients=2, mode_override="E3", malicious_ids_override=[0]
    )
    clean_cfg = build_attack_config_from_yaml(raw, num_clients=2, mode_override="E0")

    src_dir = Path(__file__).resolve().parents[1] / "src"
    app_joint = create_client_app(
        client_manifests=manifests,
        images_dir=images_dir,
        src_dir=src_dir,
        client_num_workers=0,
        device_pref="cpu",
        attack_cfg=joint_cfg,
    )
    app_clean = create_client_app(
        client_manifests=manifests,
        images_dir=images_dir,
        src_dir=src_dir,
        client_num_workers=0,
        device_pref="cpu",
        attack_cfg=clean_cfg,
    )

    torch.manual_seed(42)
    init_model = create_resnet18(num_classes=7, pretrained=False)
    init_arrays = model_to_array_record(init_model)

    def _call_client(app: object, partition_id: int) -> dict[str, torch.Tensor]:
        msg = Message(
            content=RecordDict(
                {
                    "arrays": init_arrays,
                    "config": ConfigRecord(
                        {
                            "server-round": 1,
                            "local_epochs": 1,
                            "batch_size": 5,
                            "learning_rate": 3e-4,
                            "weight_decay": 1e-4,
                            "optimizer": "adamw",
                            "seed": 42,
                        }
                    ),
                }
            ),
            metadata=Metadata(
                run_id=1,
                message_id=f"req_{partition_id}",
                src_node_id=0,
                dst_node_id=partition_id + 1,
                reply_to_message_id="",
                group_id="1",
                created_at=0.0,
                ttl=60.0,
                message_type="train",
            ),
        )
        ctx = Context(
            run_id=1,
            node_id=partition_id + 1,
            node_config=UserConfig({"partition-id": partition_id}),
            state=RecordDict(),
            run_config=UserConfig(),
        )
        reply = app(msg, ctx)
        return reply.content["arrays"].to_torch_state_dict()

    # Client 1 is benign in joint mode -> must match clean client 1 bit-for-bit
    benign_joint = _call_client(app_joint, partition_id=1)
    benign_clean = _call_client(app_clean, partition_id=1)
    for k in benign_clean:
        assert torch.allclose(benign_joint[k], benign_clean[k], atol=1e-6)

    # Client 0 is malicious in joint mode -> must differ significantly from clean client 0
    mal_joint = _call_client(app_joint, partition_id=0)
    mal_clean = _call_client(app_clean, partition_id=0)
    diff_norm = sum(float((mal_joint[k] - mal_clean[k]).abs().sum()) for k in mal_clean)
    assert diff_norm > 0.1

    # Verify E2 model-only applies exact 2.0x scaling ONCE to trainable parameters only
    model_only_cfg = build_attack_config_from_yaml(
        raw,
        num_clients=2,
        mode_override="E2",
        malicious_ids_override=[0],
        scale_factor_override=2.0,
        scale_buffers_override=False,
    )
    app_model_only = create_client_app(
        client_manifests=manifests,
        images_dir=images_dir,
        src_dir=src_dir,
        client_num_workers=0,
        device_pref="cpu",
        attack_cfg=model_only_cfg,
    )
    mal_e2 = _call_client(app_model_only, partition_id=0)
    init_sd = init_arrays.to_torch_state_dict()
    trainable_keys = {name for name, _ in init_model.named_parameters()}
    for k in mal_e2:
        if k in trainable_keys:
            expected = init_sd[k] + 2.0 * (mal_clean[k] - init_sd[k])
            assert torch.allclose(mal_e2[k], expected, atol=1e-5), k
        else:
            # BatchNorm running_mean/running_var must remain unscaled at local values
            assert torch.allclose(mal_e2[k], mal_clean[k], atol=1e-6), k


def _setup_synthetic_sim_env(
    tmp_path: Path,
) -> tuple[ProjectPaths, pd.DataFrame, pd.DataFrame, Path]:
    project_root = tmp_path / "repo"
    (project_root / "configs").mkdir(parents=True)
    real_configs = Path(__file__).resolve().parents[1] / "configs"
    for cfg_file in real_configs.glob("*.yaml"):
        shutil.copy2(cfg_file, project_root / "configs" / cfg_file.name)

    data_root = tmp_path / "HAM10000"
    images_dir = data_root / "extracted"
    images_dir.mkdir(parents=True)

    img_idx = 0

    def _build_split(prefix: str, n_lesions: int) -> pd.DataFrame:
        nonlocal img_idx
        rows = []
        for l_idx in range(n_lesions):
            dx = CLASSES[l_idx % len(CLASSES)]
            lid = f"{prefix}_L{l_idx:04d}"
            for _ in range(1 + (l_idx % 2)):
                image_id = f"{prefix}_IMG_{img_idx:05d}"
                Image.new("RGB", (48, 48), color=(40 + (img_idx % 160), 80, 120)).save(
                    images_dir / f"{image_id}.jpg"
                )
                rows.append({"lesion_id": lid, "image_id": image_id, "dx": dx})
                img_idx += 1
        return pd.DataFrame(rows)

    train_df = _build_split("TR", 35)
    val_df = _build_split("VA", 14)

    real_src_dir = Path(__file__).resolve().parents[1] / "src"

    class _TestPaths(ProjectPaths):
        @property
        def src_dir(self) -> Path:
            return real_src_dir

    paths = _TestPaths(
        project_root=project_root,
        data_root=data_root,
        experiment_root=tmp_path / "experiments",
        checkpoint_root=tmp_path / "checkpoints",
    )
    return paths, train_df, val_df, images_dir


def test_clean_mode_equivalence_and_synthetic_attack_modes(tmp_path: Path) -> None:
    paths, train_df, val_df, images_dir = _setup_synthetic_sim_env(tmp_path)

    # Protected Milestone 2 baseline name must be rejected for attack runs
    with pytest.raises(ValueError, match="protected"):
        run_attack_experiment(
            experiment="E3",
            mode="smoke",
            num_clients=3,
            num_rounds=1,
            malicious_client_ids=[0],
            run_name="baseline_20c_5r",
            paths=paths,
            train_df_override=train_df,
            val_df_override=val_df,
            images_dir_override=images_dir,
        )

    # E0 clean attack run must match baseline run_federated_baseline cleanly
    base_summary = run_federated_baseline(
        mode="smoke",
        num_clients=3,
        num_rounds=2,
        local_epochs=1,
        batch_size=8,
        learning_rate=1e-3,
        seed=42,
        pretrained=False,
        client_num_workers=0,
        device_override="cpu",
        run_name="baseline_equiv_check",
        paths=paths,
        train_df_override=train_df,
        val_df_override=val_df,
        images_dir_override=images_dir,
    )
    e0_summary = run_attack_experiment(
        experiment="E0",
        mode="smoke",
        num_clients=3,
        num_rounds=2,
        local_epochs=1,
        batch_size=8,
        learning_rate=1e-3,
        seed=42,
        pretrained=False,
        client_num_workers=0,
        device_override="cpu",
        run_name="e0_clean_check",
        paths=paths,
        train_df_override=train_df,
        val_df_override=val_df,
        images_dir_override=images_dir,
    )
    assert e0_summary.best_accuracy == pytest.approx(base_summary.best_accuracy)
    for r_b, r_e0 in zip(base_summary.rounds_history, e0_summary.rounds_history, strict=True):
        assert r_b["accuracy"] == pytest.approx(r_e0["accuracy"])
        assert r_b["loss"] == pytest.approx(r_e0["loss"], abs=1e-5)

    # Synthetic smoke simulation across E1 (data_only), E2 (model_only), and E3 (joint)
    for exp_code, expected_mode in (
        ("E1", "data_only"),
        ("E2", "model_only"),
        ("E3", "joint"),
    ):
        summary = run_attack_experiment(
            experiment=exp_code,
            mode="smoke",
            num_clients=3,
            num_rounds=2,
            local_epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            seed=42,
            pretrained=False,
            client_num_workers=0,
            device_override="cpu",
            malicious_client_ids=[0],
            run_name=f"synth_{exp_code}",
            paths=paths,
            train_df_override=train_df,
            val_df_override=val_df,
            images_dir_override=images_dir,
        )
        assert summary.attack_mode == expected_mode
        assert summary.final_asr is not None
        assert 0.0 <= summary.final_asr <= 1.0

        run_json = json.loads((summary.experiment_dir / "run_summary.json").read_text())
        assert run_json["attack_mode"] == expected_mode
        assert run_json["malicious_client_ids"] == [0]
        assert run_json["target_class"] == "mel"
        assert run_json["poison_rate"] == pytest.approx(0.10)
        assert run_json["model_update_scale"] == pytest.approx(2.0)
        assert run_json["asr_eligible_samples"] > 0
