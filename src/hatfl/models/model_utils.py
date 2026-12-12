"""Model parameter serialization, Flower ArrayRecord helpers, and local train/eval loops."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from flwr.app import ArrayRecord
from numpy.typing import NDArray
from torch.utils.data import DataLoader


def get_float_state_keys(model: nn.Module) -> list[str]:
    """Return ordered state_dict keys whose tensors are floating-point.

    Excludes integer buffers such as BatchNorm `num_batches_tracked` so FedAvg
    never averages integer counters as floats while preserving `running_mean`/`running_var`.
    """
    return [
        key
        for key, tensor in model.state_dict().items()
        if torch.is_floating_point(tensor)
    ]


def get_parameters(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    """Extract detached CPU floating-point state_dict tensors from a model."""
    return OrderedDict(
        (key, tensor.detach().cpu().clone())
        for key, tensor in model.state_dict().items()
        if torch.is_floating_point(tensor)
    )


def set_parameters(
    model: nn.Module,
    parameters: Mapping[str, torch.Tensor | NDArray[np.floating]],
    strict_float_keys: bool = True,
) -> None:
    """Load floating-point parameters and BatchNorm running statistics into a model."""
    expected_keys = get_float_state_keys(model)
    incoming_keys = list(parameters.keys())

    if strict_float_keys and set(incoming_keys) != set(expected_keys):
        missing = sorted(set(expected_keys) - set(incoming_keys))
        unexpected = sorted(set(incoming_keys) - set(expected_keys))
        raise ValueError(
            f"Parameter key mismatch (missing={missing[:5]}, unexpected={unexpected[:5]})."
        )

    current_state = model.state_dict()
    to_load: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in expected_keys:
        if key not in parameters:
            continue
        raw_val = parameters[key]
        tensor_val = (
            raw_val.detach().clone()
            if isinstance(raw_val, torch.Tensor)
            else torch.as_tensor(raw_val)
        )
        target_tensor = current_state[key]
        if tensor_val.shape != target_tensor.shape:
            raise ValueError(
                f"Shape mismatch for '{key}': expected {tuple(target_tensor.shape)}, "
                f"got {tuple(tensor_val.shape)}."
            )
        to_load[key] = tensor_val.to(device=target_tensor.device, dtype=target_tensor.dtype)

    model.load_state_dict(to_load, strict=False)


def parameters_to_ndarrays(model: nn.Module) -> list[NDArray[np.floating]]:
    """Serialize floating-point model state_dict tensors into ordered NumPy arrays."""
    return [tensor.numpy() for tensor in get_parameters(model).values()]


def ndarrays_to_parameters(
    model: nn.Module,
    arrays: Sequence[NDArray[np.floating]],
) -> OrderedDict[str, torch.Tensor]:
    """Map ordered NumPy arrays back onto the model's floating-point state_dict keys."""
    keys = get_float_state_keys(model)
    if len(arrays) != len(keys):
        raise ValueError(f"Expected {len(keys)} arrays, got {len(arrays)}.")
    return OrderedDict(
        (key, torch.from_numpy(np.asarray(arr))) for key, arr in zip(keys, arrays, strict=True)
    )


def model_to_array_record(model: nn.Module) -> ArrayRecord:
    """Convert floating-point model state_dict tensors into a Flower ArrayRecord."""
    return ArrayRecord(get_parameters(model))


def array_record_to_model(model: nn.Module, array_record: ArrayRecord) -> None:
    """Load a Flower ArrayRecord into a PyTorch model safely."""
    set_parameters(model, array_record.to_torch_state_dict(keep_input=True))


def build_optimizer(
    params: Iterable[torch.nn.Parameter],
    optimizer_name: str = "adamw",
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Construct a PyTorch optimizer from configuration parameters."""
    name = optimizer_name.strip().lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'.")


def train_local_epochs(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    epochs: int = 1,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    optimizer_name: str = "adamw",
) -> tuple[float, float, int]:
    """Train a model locally for `epochs` epochs and return (avg_loss, accuracy, num_samples)."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")

    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(
        model.parameters(),
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for _ in range(epochs):
        for batch in dataloader:
            images, labels = batch[0], batch[1]
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, dtype=torch.long, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training dataloader produced 0 samples.")

    return total_loss / total_samples, total_correct / total_samples, total_samples


def predict_and_evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[float, list[int], list[int]]:
    """Evaluate a model on a dataloader and return (avg_loss, y_true, y_pred)."""
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch[0], batch[1]
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, dtype=torch.long, non_blocking=(device.type == "cuda"))

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            preds = logits.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Evaluation dataloader produced 0 samples.")

    return total_loss / total_samples, y_true, y_pred
