"""Pixel-space image trigger generation and application for backdoor attacks."""

from __future__ import annotations

import numpy as np
from PIL import Image

SUPPORTED_TRIGGER_TYPES: tuple[str, ...] = ("checkerboard",)
SUPPORTED_TRIGGER_POSITIONS: tuple[str, ...] = (
    "bottom-right",
    "bottom-left",
    "top-right",
    "top-left",
)


def generate_checkerboard_patch(
    size: int = 5,
    light_value: int = 255,
    dark_value: int = 0,
) -> np.ndarray:
    """Generate a high-contrast RGB checkerboard trigger patch of shape (size, size, 3)."""
    if size <= 0:
        raise ValueError(f"Trigger size must be positive, got {size}.")
    if not (0 <= dark_value <= 255 and 0 <= light_value <= 255):
        raise ValueError("Trigger pixel intensities must be in [0, 255].")

    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    mask = ((rows + cols) % 2) == 0

    patch = np.full((size, size, 3), fill_value=dark_value, dtype=np.uint8)
    patch[mask] = light_value
    return patch


def compute_trigger_coordinates(
    width: int,
    height: int,
    trigger_size: int,
    position: str = "bottom-right",
) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) bounding box for placing a square trigger on an image."""
    if trigger_size <= 0:
        raise ValueError(f"Trigger size must be positive, got {trigger_size}.")
    if trigger_size > width or trigger_size > height:
        raise ValueError(
            f"Trigger size {trigger_size} exceeds image dimensions ({width}x{height})."
        )

    pos = position.strip().lower()
    if pos not in SUPPORTED_TRIGGER_POSITIONS:
        raise ValueError(
            f"Unsupported trigger position '{position}'. "
            f"Expected one of {SUPPORTED_TRIGGER_POSITIONS}."
        )

    if pos == "bottom-right":
        return width - trigger_size, height - trigger_size, width, height
    if pos == "bottom-left":
        return 0, height - trigger_size, trigger_size, height
    if pos == "top-right":
        return width - trigger_size, 0, width, trigger_size
    return 0, 0, trigger_size, trigger_size


def apply_trigger_to_pil(
    image: Image.Image,
    trigger_type: str = "checkerboard",
    trigger_size: int = 5,
    position: str = "bottom-right",
    light_value: int = 255,
    dark_value: int = 0,
) -> Image.Image:
    """Return a new RGB PIL Image with a pixel-space trigger applied without mutating input."""
    t_type = trigger_type.strip().lower()
    if t_type not in SUPPORTED_TRIGGER_TYPES:
        raise ValueError(
            f"Unsupported trigger type '{trigger_type}'. "
            f"Expected one of {SUPPORTED_TRIGGER_TYPES}."
        )

    rgb = image.convert("RGB")
    width, height = rgb.size
    x0, y0, x1, y1 = compute_trigger_coordinates(
        width=width,
        height=height,
        trigger_size=trigger_size,
        position=position,
    )

    arr = np.array(rgb, dtype=np.uint8, copy=True)
    patch = generate_checkerboard_patch(
        size=trigger_size,
        light_value=light_value,
        dark_value=dark_value,
    )
    arr[y0:y1, x0:x1, :] = patch
    return Image.fromarray(arr, mode="RGB")
