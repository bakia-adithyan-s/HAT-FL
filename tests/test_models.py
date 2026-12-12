"""Synthetic unit tests for ResNet18 model creation and parameter serialization."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hatfl.models import (
    array_record_to_model,
    create_resnet18,
    get_float_state_keys,
    get_parameters,
    model_to_array_record,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    predict_and_evaluate,
    select_device,
    set_parameters,
    train_local_epochs,
)


def test_create_resnet18_architecture_and_device_selection() -> None:
    model = create_resnet18(num_classes=7, in_channels=3, pretrained=False, dropout=0.0)
    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (4, 7)

    dropout_model = create_resnet18(num_classes=7, in_channels=3, pretrained=False, dropout=0.2)
    assert dropout_model(x).shape == (4, 7)

    assert select_device("cpu") == torch.device("cpu")
    auto_dev = select_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}

    with pytest.raises(ValueError, match="in_channels=3"):
        create_resnet18(num_classes=7, in_channels=1, pretrained=True)


def test_parameter_serialization_excludes_int_buffers_and_preserves_running_stats() -> None:
    model_a = create_resnet18(num_classes=7, pretrained=False)
    model_b = create_resnet18(num_classes=7, pretrained=False)

    # Run a forward pass in train mode so BatchNorm running stats & num_batches_tracked change
    model_a.train()
    _ = model_a(torch.randn(4, 3, 224, 224) * 3.0 + 2.0)

    float_keys = get_float_state_keys(model_a)
    assert all("num_batches_tracked" not in k for k in float_keys)
    assert any(k.endswith("running_mean") for k in float_keys)
    assert any(k.endswith("running_var") for k in float_keys)

    params_a = get_parameters(model_a)
    assert list(params_a.keys()) == float_keys
    assert all(torch.is_floating_point(t) for t in params_a.values())

    # Round-trip via Flower ArrayRecord
    record = model_to_array_record(model_a)
    array_record_to_model(model_b, record)

    for k in float_keys:
        assert torch.allclose(model_a.state_dict()[k], model_b.state_dict()[k])

    # Verify integer num_batches_tracked remained int64 on model_b
    assert model_b.bn1.num_batches_tracked.dtype == torch.int64

    # Round-trip via NumPy array list
    arrays = parameters_to_ndarrays(model_a)
    reconstructed = ndarrays_to_parameters(model_a, arrays)
    assert set(reconstructed.keys()) == set(float_keys)


def test_set_parameters_rejects_mismatch() -> None:
    model = create_resnet18(num_classes=7, pretrained=False)
    params = get_parameters(model)
    params.pop(next(iter(params)))
    with pytest.raises(ValueError, match="Parameter key mismatch"):
        set_parameters(model, params)


def test_local_train_and_eval_on_synthetic_tensors() -> None:
    torch.manual_seed(42)
    model = create_resnet18(num_classes=7, pretrained=False)
    images = torch.randn(12, 3, 224, 224)
    labels = torch.randint(0, 7, (12,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=True)

    before = {k: v.clone() for k, v in get_parameters(model).items()}
    loss, acc, n_samples = train_local_epochs(
        model, loader, device=torch.device("cpu"), epochs=1, learning_rate=1e-3
    )
    assert n_samples == 12
    assert loss > 0.0
    assert 0.0 <= acc <= 1.0

    after = get_parameters(model)
    assert any(not torch.equal(before[k], after[k]) for k in before)

    eval_loss, y_true, y_pred = predict_and_evaluate(model, loader, device=torch.device("cpu"))
    assert eval_loss > 0.0
    assert len(y_true) == 12
    assert len(y_pred) == 12
