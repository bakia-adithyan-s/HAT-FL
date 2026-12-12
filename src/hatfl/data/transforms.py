"""Image preprocessing and augmentation pipelines for HAM10000."""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Build stochastic training transforms with 224x224 resizing and ImageNet normalization."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}.")

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Build deterministic validation/test transforms with ImageNet normalization."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}.")

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """Return appropriate transforms for 'train' or evaluation ('val', 'test', 'eval')."""
    normalized = split.strip().lower()
    if normalized == "train":
        return build_train_transforms(image_size=image_size)
    if normalized in {"val", "test", "eval"}:
        return build_eval_transforms(image_size=image_size)
    raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', 'test', or 'eval'.")
