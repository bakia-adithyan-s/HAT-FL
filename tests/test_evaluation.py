"""Synthetic unit tests for evaluation metrics and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hatfl.data.mnist import MNIST_CLASSES
from hatfl.evaluation import (
    compute_classification_metrics,
    evaluate_global_model,
    to_flower_metric_record,
)
from hatfl.models import create_resnet18_mnist
from hatfl.utils import load_checkpoint, save_checkpoint


def test_compute_classification_metrics_preserves_class_order_and_values() -> None:
    # Two examples per class (20 total); 18 correct, 2 misclassified (3->5, 6->0)
    y_true = [i for i in range(10) for _ in range(2)]
    y_pred = list(y_true)
    y_pred[7] = 5  # true 3 -> pred 5
    y_pred[13] = 0  # true 6 -> pred 0

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        loss=0.45,
        class_names=MNIST_CLASSES,
    )

    assert metrics["class_order"] == list(MNIST_CLASSES)
    assert metrics["loss"] == pytest.approx(0.45)
    assert metrics["accuracy"] == pytest.approx(18 / 20)
    assert metrics["num_samples"] == 20
    assert len(metrics["confusion_matrix"]) == 10
    assert all(len(row) == 10 for row in metrics["confusion_matrix"])
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == 20

    assert list(metrics["per_class"].keys()) == list(MNIST_CLASSES)
    assert metrics["per_class"]["1"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["3"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["6"]["support"] == 2
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0

    record = to_flower_metric_record(metrics)
    assert record["accuracy"] == pytest.approx(18 / 20)
    assert record["num_samples"] == 20


def test_evaluate_global_model_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = create_resnet18_mnist(num_classes=10, in_channels=1, dropout=0.0)
    images = torch.randn(20, 1, 28, 28)
    labels = torch.tensor([i % 10 for i in range(20)])
    loader = DataLoader(TensorDataset(images, labels), batch_size=10, shuffle=False)

    metrics = evaluate_global_model(
        model, loader, device=torch.device("cpu"), class_names=MNIST_CLASSES
    )
    assert metrics["num_samples"] == 20
    assert len(metrics["confusion_matrix"]) == 10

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

    restored_model = create_resnet18_mnist(num_classes=10, in_channels=1, dropout=0.0)
    payload = load_checkpoint(ckpt_path, model=restored_model, map_location="cpu")
    assert payload["round"] == 1
    assert payload["seed"] == 42
    assert payload["metrics"]["accuracy"] == pytest.approx(metrics["accuracy"])

    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), restored_model.state_dict()[k].cpu())
