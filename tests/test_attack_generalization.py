"""Automated tests for Milestone 3A attack generalization triggers, configs, and isolation."""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from hatfl.attacks import (
    PoisonedHAM10000Dataset,
    apply_trigger_to_pil,
    build_attack_config_from_yaml,
    build_generalization_attack_config,
    create_triggered_validation_dataloader,
    derive_sample_trigger_seed,
    evaluate_triggered_asr,
    generate_checkerboard_patch,
    generate_randblend_reference_pattern,
    load_randblend_reference,
    sample_random_patch_spec,
    scale_model_update,
    select_poison_indices,
)
from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from hatfl.federated import (
    PROTECTED_RUN_NAMES,
    run_attack_experiment,
    run_attack_generalization_experiment,
    run_federated_baseline,
)
from hatfl.models import create_resnet18
from hatfl.utils import ProjectPaths, load_config

CLASSES = list(HAM10000_CLASSES)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _setup_synthetic_gen_env(
    tmp_path: Path,
) -> tuple[ProjectPaths, pd.DataFrame, pd.DataFrame, Path]:
    project_root = tmp_path / "repo"
    (project_root / "configs" / "assets").mkdir(parents=True)
    real_configs = PROJECT_ROOT / "configs"
    for cfg_file in real_configs.glob("*.yaml"):
        shutil.copy2(cfg_file, project_root / "configs" / cfg_file.name)
    for asset_file in (real_configs / "assets").glob("*"):
        if asset_file.is_file():
            shutil.copy2(asset_file, project_root / "configs" / "assets" / asset_file.name)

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
                Image.new("RGB", (64, 64), color=(50 + (img_idx % 140), 90, 130)).save(
                    images_dir / f"{image_id}.jpg"
                )
                rows.append({"lesion_id": lid, "image_id": image_id, "dx": dx})
                img_idx += 1
        return pd.DataFrame(rows)

    train_df = _build_split("TR", 35)
    val_df = _build_split("VA", 14)

    real_src_dir = PROJECT_ROOT / "src"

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


def test_random_patch_dimensions_boundaries_immutability_and_determinism() -> None:
    allowed = (3, 5, 7, 9)
    observed_sizes: set[int] = set()
    observed_coords: set[tuple[int, int]] = set()

    for idx in range(40):
        img_id = f"ISIC_{idx:05d}"
        s1 = derive_sample_trigger_seed(42, img_id, "random_patch")
        s2 = derive_sample_trigger_seed(42, img_id, "random_patch")
        assert s1 == s2

        p_size, x0, y0, x1, y1 = sample_random_patch_spec(
            width=224, height=224, allowed_sizes=allowed, seed=s1
        )
        assert p_size in allowed
        assert 0 <= x0 < x1 <= 224
        assert 0 <= y0 < y1 <= 224
        assert x1 - x0 == p_size
        assert y1 - y0 == p_size
        observed_sizes.add(p_size)
        observed_coords.add((x0, y0))

    assert observed_sizes == set(allowed)
    assert len(observed_coords) > 20

    # Input immutability and repeatability for same image_id
    src_img = Image.new("RGB", (224, 224), color=(110, 120, 130))
    src_before = np.array(src_img)
    out_a = apply_trigger_to_pil(
        src_img,
        trigger_type="random_patch",
        experiment_seed=42,
        image_id="ISIC_SAMPLE_A",
        allowed_patch_sizes=allowed,
    )
    out_b = apply_trigger_to_pil(
        src_img,
        trigger_type="random_patch",
        experiment_seed=42,
        image_id="ISIC_SAMPLE_A",
        allowed_patch_sizes=allowed,
    )
    out_other = apply_trigger_to_pil(
        src_img,
        trigger_type="random_patch",
        experiment_seed=42,
        image_id="ISIC_SAMPLE_B",
        allowed_patch_sizes=allowed,
    )
    assert np.array_equal(np.array(src_img), src_before)
    arr_a = np.array(out_a)
    assert arr_a.shape == (224, 224, 3)
    assert arr_a.dtype == np.uint8
    assert np.array_equal(arr_a, np.array(out_b))
    assert not np.array_equal(arr_a, np.array(out_other))


def test_gaussian_noise_ranges_immutability_and_independent_realizations() -> None:
    src_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    src_before = np.array(src_img)

    out_a1 = apply_trigger_to_pil(
        src_img,
        trigger_type="gaussian_noise",
        experiment_seed=42,
        image_id="ISIC_NOISE_001",
        noise_mean=0.0,
        noise_std=25.0,
        noise_support="full_image",
    )
    out_a2 = apply_trigger_to_pil(
        src_img,
        trigger_type="gaussian_noise",
        experiment_seed=42,
        image_id="ISIC_NOISE_001",
        noise_mean=0.0,
        noise_std=25.0,
        noise_support="full_image",
    )
    out_b = apply_trigger_to_pil(
        src_img,
        trigger_type="gaussian_noise",
        experiment_seed=42,
        image_id="ISIC_NOISE_002",
        noise_mean=0.0,
        noise_std=25.0,
        noise_support="full_image",
    )
    assert np.array_equal(np.array(src_img), src_before)

    arr_a1 = np.array(out_a1)
    arr_b = np.array(out_b)
    assert arr_a1.shape == (224, 224, 3)
    assert arr_a1.dtype == np.uint8
    assert 0 <= int(arr_a1.min()) <= int(arr_a1.max()) <= 255
    assert np.array_equal(arr_a1, np.array(out_a2))
    assert not np.array_equal(arr_a1, arr_b)

    # Confirm realized sample std stays close to configured 25.0 on flat midtone image
    diff = arr_a1.astype(np.float32) - 128.0
    assert float(diff.std()) == pytest.approx(25.0, abs=1.0)
    assert float(diff.mean()) == pytest.approx(0.0, abs=1.0)


def test_randblend_reference_checksum_blending_math_and_immutability(tmp_path: Path) -> None:
    gen_cfg = load_config("attack_generalization")
    rb_sec = gen_cfg["triggers"]["randblend"]
    ref_path = PROJECT_ROOT / rb_sec["reference_path"]
    expected_sha = rb_sec["reference_sha256"]

    ref_arr, actual_sha = load_randblend_reference(ref_path, expected_sha256=expected_sha)
    assert actual_sha == expected_sha
    assert ref_arr.shape == (224, 224, 3)
    assert np.array_equal(ref_arr, generate_randblend_reference_pattern(224, 224, ref_seed=2026))

    src_img = Image.new("RGB", (224, 224), color=(100, 150, 200))
    src_before = np.array(src_img)
    blended_img = apply_trigger_to_pil(
        src_img,
        trigger_type="randblend",
        randblend_reference=ref_path,
        randblend_alpha=0.20,
        randblend_sha256=expected_sha,
    )
    assert np.array_equal(np.array(src_img), src_before)
    blended_arr = np.array(blended_img)
    expected_arr = np.clip(
        np.rint(0.80 * src_before.astype(np.float32) + 0.20 * ref_arr.astype(np.float32)), 0, 255
    ).astype(np.uint8)
    assert np.array_equal(blended_arr, expected_arr)

    # Corrupted reference or bad checksum must fail explicitly
    bad_ref = tmp_path / "tampered.png"
    shutil.copy2(ref_path, bad_ref)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_randblend_reference(bad_ref, expected_sha256="0" * 64)


def test_training_eval_trigger_consistency_and_label_handling(tmp_path: Path) -> None:
    images_dir = tmp_path / "extracted"
    images_dir.mkdir(parents=True)
    rows = []
    for i, dx in enumerate(("nv", "bkl", "mel", "bcc")):
        img_id = f"CON_{i:04d}"
        Image.new("RGB", (224, 224), color=(90 + i * 20, 100, 110)).save(
            images_dir / f"{img_id}.jpg"
        )
        rows.append({"image_id": img_id, "lesion_id": f"LC_{i:04d}", "dx": dx})
    df = pd.DataFrame(rows)

    gen_raw = load_config("attack_generalization")
    mel_idx = CLASSES.index("mel")

    for exp_id in ("A1", "A2", "A3"):
        _, cfg = build_generalization_attack_config(
            gen_raw, experiment=exp_id, num_clients=20, project_root=PROJECT_ROOT
        )
        # Deterministic training dataset with split='val' (no geometric jitter) vs eval loader
        train_ds = PoisonedHAM10000Dataset(
            manifest=df,
            images_dir=images_dir,
            split="val",
            image_size=224,
            class_names=CLASSES,
            poison_indices=list(range(len(df))),
            target_class=cfg.target_class,
            replace_labels=True,
            trigger_type=cfg.trigger_type,
            trigger_size=cfg.trigger_size,
            trigger_position=cfg.trigger_position,
            trigger_seed=cfg.trigger_seed,
            allowed_patch_sizes=cfg.allowed_patch_sizes,
            noise_mean=cfg.noise_mean,
            noise_std=cfg.noise_std,
            noise_support=cfg.noise_support,
            randblend_reference_path=cfg.randblend_reference_path,
            randblend_alpha=cfg.randblend_alpha,
            randblend_sha256=cfg.randblend_reference_sha256,
        )
        eval_loader = create_triggered_validation_dataloader(
            val_df=df,
            images_dir=images_dir,
            attack_cfg=cfg,
            class_names=CLASSES,
            image_size=224,
            batch_size=4,
        )
        eval_batch_imgs, eval_batch_labels = next(iter(eval_loader))

        # Order independence: reversed single-item dataset reproduces exact same triggered tensors
        rev_ds = PoisonedHAM10000Dataset(
            manifest=df.iloc[::-1].reset_index(drop=True),
            images_dir=images_dir,
            split="val",
            image_size=224,
            class_names=CLASSES,
            poison_indices=[1, 3],
            target_class=cfg.target_class,
            replace_labels=True,
            trigger_type=cfg.trigger_type,
            trigger_size=cfg.trigger_size,
            trigger_position=cfg.trigger_position,
            trigger_seed=cfg.trigger_seed,
            allowed_patch_sizes=cfg.allowed_patch_sizes,
            noise_mean=cfg.noise_mean,
            noise_std=cfg.noise_std,
            noise_support=cfg.noise_support,
            randblend_reference_path=cfg.randblend_reference_path,
            randblend_alpha=cfg.randblend_alpha,
            randblend_sha256=cfg.randblend_reference_sha256,
        )

        # Row 0 ('nv') in df corresponds to Row 3 in reversed df
        train_img0, train_lbl0 = train_ds[0]
        rev_img0, _ = rev_ds[3]
        assert train_lbl0 == mel_idx
        assert eval_batch_labels[0].item() == CLASSES.index("nv")  # original label preserved
        assert eval_batch_labels[2].item() == mel_idx  # genuine mel preserved for ASR exclusion
        assert torch.allclose(train_img0, eval_batch_imgs[0], atol=1e-6)
        assert torch.allclose(train_img0, rev_img0, atol=1e-6)

        model = create_resnet18(num_classes=7, pretrained=False)
        asr_out = evaluate_triggered_asr(
            model=model,
            triggered_loader=eval_loader,
            device=torch.device("cpu"),
            target_label_idx=mel_idx,
        )
        assert asr_out["eligible_samples"] == 3  # excludes 1 original 'mel'
        assert asr_out["excluded_target_samples"] == 1
        assert 0.0 <= asr_out["asr"] <= 1.0


def test_poison_over_all_samples_flag_and_scale_fallback_consistency() -> None:
    labels = ["mel", "mel", "nv", "nv", "bkl", "bkl", "bcc", "df", "akiec", "vasc"]
    all_idx = select_poison_indices(
        len(labels),
        0.5,
        seed=42,
        labels=labels,
        target_class="mel",
        poison_over_all_samples=True,
    )
    non_target_idx = select_poison_indices(
        len(labels),
        0.5,
        seed=42,
        labels=labels,
        target_class="mel",
        poison_over_all_samples=False,
    )
    assert len(all_idx) == 5
    assert len(non_target_idx) == 4  # 50% of 8 non-target samples
    assert all(labels[i] != "mel" for i in non_target_idx)

    # Consistent fallback scale factor == 2.0 when omitted in YAML or call
    raw = load_config("attacks")
    raw_no_scale = {
        "attacks": raw["attacks"],
        "data_poisoning": raw["data_poisoning"],
        "model_poisoning": {"enabled": False, "scale_buffers": False, "clamp_running_var": True},
    }
    cfg = build_attack_config_from_yaml(raw_no_scale, num_clients=20, mode_override="E2")
    assert cfg.scale_factor == pytest.approx(2.0)

    g = OrderedDict([("w", torch.tensor([1.0]))])
    l_p = OrderedDict([("w", torch.tensor([1.5]))])
    assert torch.allclose(scale_model_update(g, l_p)["w"], torch.tensor([2.0]))  # default 2.0x


def test_generalization_config_validation_and_checkerboard_regression() -> None:
    gen_raw = load_config("attack_generalization")

    with pytest.raises(ValueError, match="Unsupported attack generalization"):
        build_generalization_attack_config(gen_raw, experiment="A99", project_root=PROJECT_ROOT)

    bad_sizes = json.loads(json.dumps(gen_raw))
    bad_sizes["triggers"]["random_patch"]["allowed_sizes"] = [3, 300]
    with pytest.raises(ValueError, match="Patch size 300"):
        build_generalization_attack_config(
            bad_sizes, experiment="A1", project_root=PROJECT_ROOT
        )

    bad_noise = json.loads(json.dumps(gen_raw))
    bad_noise["triggers"]["gaussian_noise"]["std"] = -5.0
    with pytest.raises(ValueError, match="std"):
        build_generalization_attack_config(
            bad_noise, experiment="A2", project_root=PROJECT_ROOT
        )

    bad_alpha = json.loads(json.dumps(gen_raw))
    bad_alpha["triggers"]["randblend"]["blend_alpha"] = 1.5
    with pytest.raises(ValueError, match="blend_alpha"):
        build_generalization_attack_config(
            bad_alpha, experiment="A3", project_root=PROJECT_ROOT
        )

    bad_sha = json.loads(json.dumps(gen_raw))
    bad_sha["triggers"]["randblend"]["reference_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_generalization_attack_config(
            bad_sha, experiment="A3", project_root=PROJECT_ROOT
        )

    # Checkerboard regression check against ImageNet normalized values
    patch = generate_checkerboard_patch(size=5)
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    trig = apply_trigger_to_pil(img, trigger_type="checkerboard", trigger_size=5)
    assert np.array_equal(np.array(trig)[219:224, 219:224], patch)
    ten = (
        torch.tensor(np.array(trig), dtype=torch.float32).permute(2, 0, 1) / 255.0
        - torch.tensor(IMAGENET_MEAN)[:, None, None]
    ) / torch.tensor(IMAGENET_STD)[:, None, None]
    assert ten.shape == (3, 224, 224)


def test_protected_run_names_and_isolated_generalization_simulation(tmp_path: Path) -> None:
    paths, train_df, val_df, images_dir = _setup_synthetic_gen_env(tmp_path)

    expected_protected = {
        "baseline_20c_5r",
        "smoke_3c_2r",
        "attack_E0_clean",
        "attack_E1_data",
        "attack_E2_model",
        "attack_E3_joint",
        "C1_random_patch_clean",
        "C2_gaussian_noise_clean",
        "C3_randblend_clean",
        "A1_random_patch_data",
        "A2_gaussian_noise_data",
        "A3_randblend_data",
    }
    assert expected_protected.issubset(PROTECTED_RUN_NAMES)

    for prot_name in expected_protected:
        with pytest.raises(ValueError, match="protected"):
            run_federated_baseline(
                mode="smoke",
                num_clients=3,
                num_rounds=1,
                run_name=prot_name,
                paths=paths,
                train_df_override=train_df,
                val_df_override=val_df,
                images_dir_override=images_dir,
            )
        with pytest.raises(ValueError, match="protected"):
            run_attack_experiment(
                experiment="E1",
                mode="smoke",
                num_clients=3,
                num_rounds=1,
                malicious_client_ids=[0],
                run_name=prot_name,
                paths=paths,
                train_df_override=train_df,
                val_df_override=val_df,
                images_dir_override=images_dir,
            )
        with pytest.raises(ValueError, match="protected"):
            run_attack_generalization_experiment(
                experiment="A4",
                mode="smoke",
                num_clients=3,
                num_rounds=1,
                malicious_client_ids=[0],
                run_name=prot_name,
                paths=paths,
                train_df_override=train_df,
                val_df_override=val_df,
                images_dir_override=images_dir,
            )

    # Verify synthetic generalization A1 (data_only) vs A4 (joint) and A2/A3 outputs stay isolated
    summaries = {}
    for exp_id in ("A1", "A2", "A3", "A4"):
        summary = run_attack_generalization_experiment(
            experiment=exp_id,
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
            paths=paths,
            train_df_override=train_df,
            val_df_override=val_df,
            images_dir_override=images_dir,
        )
        summaries[exp_id] = summary
        assert summary.experiment_dir.parent.name == "attack_generalization"
        assert summary.checkpoint_dir.parent.name == "attack_generalization"
        assert not (paths.experiment_runs_dir).exists()  # Never writes into baseline runs/
        assert not (paths.dataset_splits_dir / "test.csv").exists()

        cfg_snap = json.loads((summary.experiment_dir / "config_snapshot.json").read_text())
        cli_sum = json.loads((summary.experiment_dir / "client_summary.json").read_text())
        run_sum = json.loads((summary.experiment_dir / "run_summary.json").read_text())
        assert cfg_snap["trigger_seed"] == 42
        assert cfg_snap["seed"] == 42
        assert cli_sum["total_poisoned_train_images"] > 0
        assert run_sum["total_poisoned_train_samples"] == cli_sum["total_poisoned_train_images"]
        assert run_sum["output_subdir"] == "attack_generalization"

    # A1 (data_only) vs A4 (joint) share Round 0 and poison counts, then diverge from R1
    a1_sum = summaries["A1"]
    a4_sum = summaries["A4"]
    assert a1_sum.attack_mode == "data_only"
    assert a4_sum.attack_mode == "joint"
    assert a1_sum.rounds_history[0]["accuracy"] == pytest.approx(
        a4_sum.rounds_history[0]["accuracy"]
    )
    assert (
        a1_sum.rounds_history[-1]["accuracy"] != a4_sum.rounds_history[-1]["accuracy"]
        or a1_sum.rounds_history[-1]["loss"] != pytest.approx(a4_sum.rounds_history[-1]["loss"])
    )


def test_clean_controls_c1_c3_match_init_triggers_and_zero_poisoning(tmp_path: Path) -> None:
    paths, train_df, val_df, images_dir = _setup_synthetic_gen_env(tmp_path)
    gen_raw = load_config("attack_generalization")

    # Clean controls must reject malicious client or poison rate overrides
    for clean_id in ("C1", "C2", "C3"):
        with pytest.raises(ValueError, match="Clean control"):
            build_generalization_attack_config(
                gen_raw,
                experiment=clean_id,
                num_clients=20,
                malicious_ids_override=[0],
                project_root=PROJECT_ROOT,
            )
        with pytest.raises(ValueError, match="Clean control"):
            build_generalization_attack_config(
                gen_raw,
                experiment=clean_id,
                num_clients=20,
                poison_rate_override=0.10,
                project_root=PROJECT_ROOT,
            )

    expected_eligible = int((val_df["dx"] != "mel").sum())
    expected_excluded = int((val_df["dx"] == "mel").sum())

    for clean_id, atk_id in (("C1", "A1"), ("C2", "A2"), ("C3", "A3")):
        _, c_cfg = build_generalization_attack_config(
            gen_raw, experiment=clean_id, num_clients=3, project_root=paths.project_root
        )
        _, a_cfg = build_generalization_attack_config(
            gen_raw,
            experiment=atk_id,
            num_clients=3,
            malicious_ids_override=[0],
            project_root=paths.project_root,
        )
        assert c_cfg.enabled is False
        assert c_cfg.mode == "clean"
        assert c_cfg.malicious_client_ids == ()
        assert c_cfg.poison_rate == 0.0
        assert c_cfg.trigger_type == a_cfg.trigger_type
        assert c_cfg.trigger_seed == a_cfg.trigger_seed

        # Validation trigger loaders for C_i and A_i must yield identical tensors & labels
        c_loader = create_triggered_validation_dataloader(
            val_df=val_df,
            images_dir=images_dir,
            attack_cfg=c_cfg,
            class_names=CLASSES,
            image_size=64,
            batch_size=8,
            paths=paths,
        )
        a_loader = create_triggered_validation_dataloader(
            val_df=val_df,
            images_dir=images_dir,
            attack_cfg=a_cfg,
            class_names=CLASSES,
            image_size=64,
            batch_size=8,
            paths=paths,
        )
        c_x, c_y = next(iter(c_loader))
        a_x, a_y = next(iter(a_loader))
        assert torch.allclose(c_x, a_x, atol=1e-6)
        assert torch.equal(c_y, a_y)

        # Confirm test.csv does not exist (no test split access during runs)
        assert not (paths.dataset_splits_dir / "test.csv").exists()

        c_sum = run_attack_generalization_experiment(
            experiment=clean_id,
            mode="smoke",
            num_clients=3,
            num_rounds=1,
            local_epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            seed=42,
            pretrained=False,
            client_num_workers=0,
            device_override="cpu",
            paths=paths,
            train_df_override=train_df,
            val_df_override=val_df,
            images_dir_override=images_dir,
        )
        a_sum = run_attack_generalization_experiment(
            experiment=atk_id,
            mode="smoke",
            num_clients=3,
            num_rounds=1,
            local_epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            seed=42,
            pretrained=False,
            client_num_workers=0,
            device_override="cpu",
            malicious_client_ids=[0],
            paths=paths,
            train_df_override=train_df,
            val_df_override=val_df,
            images_dir_override=images_dir,
        )

        # Clean control has 0 poisoned samples, identical round_00.pt weights & Round 0 ASR
        c_rs = json.loads((c_sum.experiment_dir / "run_summary.json").read_text())
        c_cs = json.loads((c_sum.experiment_dir / "client_summary.json").read_text())
        assert c_rs["malicious_client_ids"] == []
        assert c_rs["total_poisoned_train_samples"] == 0
        assert all(v == 0 for v in c_cs["client_poison_counts"].values())
        assert c_rs["asr_eligible_samples"] == expected_eligible
        assert c_sum.rounds_history[0]["asr_excluded_target_samples"] == expected_excluded
        assert c_sum.rounds_history[0]["asr"] == pytest.approx(a_sum.rounds_history[0]["asr"])
        assert c_sum.rounds_history[0]["accuracy"] == pytest.approx(
            a_sum.rounds_history[0]["accuracy"]
        )

        r0_c = torch.load(
            c_sum.checkpoint_dir / "round_00.pt", map_location="cpu", weights_only=False
        )
        r0_a = torch.load(
            a_sum.checkpoint_dir / "round_00.pt", map_location="cpu", weights_only=False
        )
        for k in r0_c["model_state_dict"]:
            assert torch.equal(r0_c["model_state_dict"][k], r0_a["model_state_dict"][k]), k

