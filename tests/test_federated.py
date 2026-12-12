"""Unit and synthetic simulation tests for Flower FedAvg baseline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch
from flwr.app import Message, Metadata, MetricRecord, RecordDict

from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.federated import (
    build_compact_client_records,
    create_fedavg_strategy,
    run_federated_baseline,
)
from hatfl.models import (
    array_record_to_model,
    create_resnet18,
    get_parameters,
    model_to_array_record,
)
from hatfl.utils import ProjectPaths

CLASSES = list(HAM10000_CLASSES)


def _make_synthetic_split_dfs(
    images_dir: Path,
    num_train_lesions: int = 35,
    num_val_lesions: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create tiny synthetic train and val DataFrames plus RGB JPEG images."""
    from PIL import Image

    images_dir.mkdir(parents=True, exist_ok=True)
    img_idx = 0

    def _build_rows(prefix: str, n_lesions: int) -> pd.DataFrame:
        nonlocal img_idx
        rows: list[dict[str, object]] = []
        for l_idx in range(n_lesions):
            dx = CLASSES[l_idx % len(CLASSES)]
            lid = f"{prefix}_L{l_idx:04d}"
            for _ in range(1 + (l_idx % 2)):
                image_id = f"{prefix}_IMG_{img_idx:05d}"
                Image.new("RGB", (48, 48), color=(50 + (img_idx % 150), 80, 120)).save(
                    images_dir / f"{image_id}.jpg"
                )
                rows.append({"lesion_id": lid, "image_id": image_id, "dx": dx})
                img_idx += 1
        return pd.DataFrame(rows)

    return _build_rows("TR", num_train_lesions), _build_rows("VA", num_val_lesions)


def test_fedavg_arrayrecord_aggregation_weighted_average() -> None:
    model_1 = create_resnet18(num_classes=7, pretrained=False)
    model_2 = create_resnet18(num_classes=7, pretrained=False)
    agg_model = create_resnet18(num_classes=7, pretrained=False)

    with torch.no_grad():
        for p in model_1.parameters():
            p.fill_(1.0)
        for p in model_2.parameters():
            p.fill_(4.0)

    strategy = create_fedavg_strategy(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=2,
        min_evaluate_nodes=0,
        min_available_nodes=2,
    )

    meta_1 = Metadata(
        run_id=1,
        message_id="m1",
        src_node_id=1,
        dst_node_id=0,
        reply_to_message_id="req1",
        group_id="1",
        created_at=0.0,
        ttl=60.0,
        message_type="train",
    )
    meta_2 = Metadata(
        run_id=1,
        message_id="m2",
        src_node_id=2,
        dst_node_id=0,
        reply_to_message_id="req2",
        group_id="1",
        created_at=0.0,
        ttl=60.0,
        message_type="train",
    )

    msg_1 = Message(
        content=RecordDict(
            {
                "arrays": model_to_array_record(model_1),
                "metrics": MetricRecord({"num-examples": 10, "train-loss": 1.0}),
            }
        ),
        metadata=meta_1,
    )
    msg_2 = Message(
        content=RecordDict(
            {
                "arrays": model_to_array_record(model_2),
                "metrics": MetricRecord({"num-examples": 20, "train-loss": 0.5}),
            }
        ),
        metadata=meta_2,
    )

    agg_arrays, agg_metrics = strategy.aggregate_train(1, [msg_1, msg_2])
    assert agg_arrays is not None
    assert agg_metrics is not None
    array_record_to_model(agg_model, agg_arrays)

    # Weighted average of 1.0 (weight 10) and 4.0 (weight 20) must be (10 + 80) / 30 = 3.0
    expected_val = 3.0
    for name, param in agg_model.named_parameters():
        assert torch.allclose(param, torch.full_like(param, expected_val), atol=1e-5), name

    assert agg_metrics["train-loss"] == pytest.approx((1.0 * 10 + 0.5 * 20) / 30)
    assert strategy.fraction_evaluate == 0.0
    assert agg_model.bn1.num_batches_tracked.dtype == torch.int64


def test_compact_client_records_exclude_val_and_test() -> None:
    train_p0 = pd.DataFrame({"image_id": ["tr_1", "tr_2"], "dx": ["nv", "mel"]})
    val_ids = {"va_1", "va_2"}
    test_ids = {"te_1"}

    compact = build_compact_client_records({0: train_p0})
    client_img_ids = {img_id for img_id, _ in compact[0]}
    assert client_img_ids == {"tr_1", "tr_2"}
    assert client_img_ids.isdisjoint(val_ids)
    assert client_img_ids.isdisjoint(test_ids)


def test_synthetic_three_client_two_round_flower_simulation(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    (project_root / "configs").mkdir(parents=True)
    real_configs = Path(__file__).resolve().parents[1] / "configs"
    for cfg_file in real_configs.glob("*.yaml"):
        shutil.copy2(cfg_file, project_root / "configs" / cfg_file.name)

    data_root = tmp_path / "HAM10000"
    images_dir = data_root / "extracted"
    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "checkpoints"

    train_df, val_df = _make_synthetic_split_dfs(
        images_dir=images_dir, num_train_lesions=35, num_val_lesions=14
    )

    fake_paths = ProjectPaths(
        project_root=project_root,
        data_root=data_root,
        experiment_root=exp_root,
        checkpoint_root=ckpt_root,
    )

    # Point src_dir to the real repo src so Ray actors can import hatfl
    real_src_dir = Path(__file__).resolve().parents[1] / "src"

    class _TestPaths(ProjectPaths):
        @property
        def src_dir(self) -> Path:
            return real_src_dir

    test_paths = _TestPaths(
        project_root=fake_paths.project_root,
        data_root=fake_paths.data_root,
        experiment_root=fake_paths.experiment_root,
        checkpoint_root=fake_paths.checkpoint_root,
    )

    summary = run_federated_baseline(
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
        run_name="synthetic_smoke_test",
        paths=test_paths,
        train_df_override=train_df,
        val_df_override=val_df,
        images_dir_override=images_dir,
    )

    assert summary.num_clients == 3
    assert summary.num_rounds == 2
    assert len(summary.rounds_history) == 3  # Round 0 (init) + Round 1 + Round 2
    assert [r["round"] for r in summary.rounds_history] == [0, 1, 2]

    for r in summary.rounds_history:
        assert r["class_order"] == CLASSES
        assert len(r["confusion_matrix"]) == 7
        assert 0.0 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["macro_f1"] <= 1.0
        assert r["num_samples"] == len(val_df)

    # Verify round 1 & 2 received aggregated client training metrics
    assert summary.rounds_history[1]["train_loss_client_avg"] > 0.0
    assert summary.rounds_history[2]["train_loss_client_avg"] > 0.0

    # Verify artifacts & checkpoints exist outside repo
    for fname in (
        "config_snapshot.json",
        "client_summary.json",
        "metrics_history.json",
        "metrics_per_round.csv",
        "run_summary.json",
        "baseline.log",
    ):
        assert (summary.experiment_dir / fname).is_file(), f"Missing {fname}"

    for ckpt_name in ("round_00.pt", "round_01.pt", "round_02.pt", "best_model.pt"):
        assert (summary.checkpoint_dir / ckpt_name).is_file(), f"Missing {ckpt_name}"

    run_sum = json.loads((summary.experiment_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert run_sum["best_round"] == summary.best_round
    assert run_sum["best_accuracy"] == pytest.approx(summary.best_accuracy)
    assert len(get_parameters(create_resnet18(pretrained=False))) > 0
