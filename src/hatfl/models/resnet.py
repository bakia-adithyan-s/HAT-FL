"""ResNet18 classifier and device selection utilities for HAT-FL."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def select_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device from 'auto', 'cuda', or 'cpu'."""
    normalized = device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device '{device}', but CUDA is unavailable.")
        return torch.device(normalized)
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: '{device}'.")


def create_resnet18(
    num_classes: int = 7,
    in_channels: int = 3,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> nn.Module:
    """Create a ResNet18 classifier with a replaced classification head."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
    if pretrained and in_channels != 3:
        raise ValueError("Pretrained ImageNet weights require in_channels=3.")

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    if in_channels != 3:
        model.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

    in_features = model.fc.in_features
    if dropout > 0.0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)

    return model


def create_resnet18_mnist(
    num_classes: int = 10,
    in_channels: int = 1,
    dropout: float = 0.0,
) -> nn.Module:
    """Create a randomly initialized ResNet18 tailored for native 28x28 grayscale MNIST.

    Replaces the ImageNet 7x7 stride-2 stem and max-pool with a 3x3 stride-1 convolution
    and identity pooling so 28x28 spatial resolution is preserved entering layer1.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(
        in_channels,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity()

    in_features = model.fc.in_features
    if dropout > 0.0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)

    return model
