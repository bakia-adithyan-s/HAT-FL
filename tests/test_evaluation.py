"""Synthetic unit tests for evaluation metrics and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.evaluation import (
    compute_classification_metrics,
    evaluate_global_model,
    to_flower_metric_record,
)
from hatfl.models import create_resnet18
from hatfl.utils import load_checkpoint, save_checkpoint


def test_compute_classification_metrics_preserves_class_order_and_values() -> None:
    # Two examples per class (14 total); 12 correct, 2 misclassified (df->nv, vasc->mel)
    y_true = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    y_pred = [0, 0, 1, 1, 2, 2, 3, 5, 4, 4, 5, 5, 6, 4]

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        loss=0.45,
        class_names=HAM10000_CLASSES,
    )

    assert metrics["class_order"] == list(HAM10000_CLASSES)
    assert metrics["loss"] == pytest.approx(0.45)
    assert metrics["accuracy"] == pytest.approx(12 / 14)
    assert metrics["num_samples"] == 14
    assert len(metrics["confusion_matrix"]) == 7
    assert all(len(row) == 7 for row in metrics["confusion_matrix"])
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == 14

    assert list(metrics["per_class"].keys()) == list(HAM10000_CLASSES)
    assert metrics["per_class"]["akiec"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["df"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["vasc"]["support"] == 2
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0

    record = to_flower_metric_record(metrics)
    assert record["accuracy"] == pytest.approx(12 / 14)
    assert record["num_samples"] == 14


def test_evaluate_global_model_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = create_resnet18(num_classes=7, pretrained=False)
    images = torch.randn(14, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])
    loader = DataLoader(TensorDataset(images, labels), batch_size=7, shuffle=False)

    metrics = evaluate_global_model(model, loader, device=torch.device("cpu"))
    assert metrics["num_samples"] == 14
    assert len(metrics["confusion_matrix"]) == 7

    ckpt_path = save_checkpoint(
        model=model,
        checkpoint_dir=tmp_path / "ckpts",
        filename="round_01.pt",
        round_idx=1,
        metrics=metrics,
        config={"num_clients": 3},
        seed=42,
    )
    assert ckpt_path.is_file()

    restored_model = create_resnet18(num_classes=7, pretrained=False)
    payload = load_checkpoint(ckpt_path, model=restored_model, map_location="cpu")
    assert payload["round"] == 1
    assert payload["seed"] == 42
    assert payload["metrics"]["accuracy"] == pytest.approx(metrics["accuracy"])

    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), restored_model.state_dict()[k].cpu())
