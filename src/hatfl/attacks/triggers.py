"""Pixel-space image trigger generation and application for backdoor attacks."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_TRIGGER_TYPES: tuple[str, ...] = (
    "checkerboard",
    "random_patch",
    "gaussian_noise",
    "randblend",
)
SUPPORTED_TRIGGER_POSITIONS: tuple[str, ...] = (
    "bottom-right",
    "bottom-left",
    "top-right",
    "top-left",
)
SUPPORTED_RANDOM_PATCH_POSITIONS: tuple[str, ...] = ("random", "random_uniform")

DEFAULT_RANDOM_PATCH_SIZES: tuple[int, ...] = (3, 5, 7, 9)
DEFAULT_GAUSSIAN_NOISE_MEAN: float = 0.0
DEFAULT_GAUSSIAN_NOISE_STD: float = 25.0
DEFAULT_GAUSSIAN_NOISE_SUPPORT: str = "full_image"
DEFAULT_RANDBLEND_ALPHA: float = 0.20

_RANDBLEND_CACHE: dict[tuple[str, str | None], tuple[np.ndarray, str]] = {}


def derive_sample_trigger_seed(
    experiment_seed: int,
    image_id: str,
    trigger_type: str,
) -> int:
    """Derive a cross-process deterministic 64-bit seed from seed, image_id, and trigger_type."""
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a non-empty string for per-sample trigger seeding.")
    normalized_type = trigger_type.strip().lower()
    payload = f"{int(experiment_seed)}|{normalized_type}|{image_id}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def compute_file_sha256(file_path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Reference file not found: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def generate_randblend_reference_pattern(
    width: int = 224,
    height: int = 224,
    ref_seed: int = 2026,
) -> np.ndarray:
    """Generate a deterministic fixed structured+textured RGB reference pattern in [0, 255]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Reference dimensions must be positive, got ({width}, {height}).")

    rng = np.random.default_rng(ref_seed)
    uniform_noise = rng.uniform(0.0, 255.0, size=(height, width, 3))

    ys = np.linspace(0.0, 6.0 * np.pi, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 6.0 * np.pi, width, dtype=np.float32)[None, :]
    wave_r = 127.5 + 127.5 * np.sin(xs + 0.5 * ys)
    wave_g = 127.5 + 127.5 * np.cos(0.75 * xs - ys)
    wave_b = 127.5 + 127.5 * np.sin(xs - ys)
    waves = np.stack([wave_r, wave_g, wave_b], axis=-1)

    combined = 0.55 * waves + 0.45 * uniform_noise
    return np.clip(np.rint(combined), 0, 255).astype(np.uint8)


def load_randblend_reference(
    reference_path: Path,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load and checksum-verify the fixed RandBlend RGB reference pattern."""
    resolved = reference_path.resolve()
    norm_expected = expected_sha256.strip().lower() if expected_sha256 is not None else None
    cache_key = (str(resolved), norm_expected)
    if cache_key in _RANDBLEND_CACHE:
        cached_arr, cached_sha = _RANDBLEND_CACHE[cache_key]
        return cached_arr.copy(), cached_sha

    actual_sha = compute_file_sha256(resolved)
    if norm_expected is not None and actual_sha != norm_expected:
        raise ValueError(
            f"RandBlend reference SHA-256 mismatch for {resolved}: "
            f"expected {norm_expected}, got {actual_sha}."
        )

    with Image.open(resolved) as img:
        rgb = img.convert("RGB")
        arr = np.array(rgb, dtype=np.uint8, copy=True)

    _RANDBLEND_CACHE[cache_key] = (arr.copy(), actual_sha)
    return arr, actual_sha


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
    """Return (x0, y0, x1, y1) bounding box for placing a fixed-corner square trigger."""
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


def sample_random_patch_spec(
    width: int,
    height: int,
    allowed_sizes: Sequence[int] = DEFAULT_RANDOM_PATCH_SIZES,
    seed: int = 42,
) -> tuple[int, int, int, int, int]:
    """Sample deterministic (size, x0, y0, x1, y1) uniformly across allowed sizes and valid box."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    if not allowed_sizes:
        raise ValueError("allowed_sizes must be non-empty for random_patch trigger.")

    clean_sizes: list[int] = []
    for raw_s in allowed_sizes:
        if isinstance(raw_s, bool) or not isinstance(raw_s, int):
            raise ValueError(f"Patch sizes must be integers, got {raw_s!r}.")
        if raw_s <= 0 or raw_s > width or raw_s > height:
            raise ValueError(
                f"Patch size {raw_s} must be in [1, min({width}, {height})]."
            )
        clean_sizes.append(raw_s)

    rng = np.random.default_rng(seed)
    size_idx = int(rng.integers(0, len(clean_sizes)))
    patch_size = clean_sizes[size_idx]
    x0 = int(rng.integers(0, width - patch_size + 1))
    y0 = int(rng.integers(0, height - patch_size + 1))
    return patch_size, x0, y0, x0 + patch_size, y0 + patch_size


def apply_gaussian_noise_to_array(
    arr: np.ndarray,
    mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN,
    std: float = DEFAULT_GAUSSIAN_NOISE_STD,
    support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    seed: int = 42,
) -> np.ndarray:
    """Apply deterministic additive pixel-space Gaussian noise without mutating input array."""
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}.")
    if not math.isfinite(mean):
        raise ValueError(f"Gaussian noise mean must be finite, got {mean}.")
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"Gaussian noise std must be finite and > 0.0, got {std}.")

    norm_support = support.strip().lower()
    if norm_support != "full_image":
        raise ValueError(
            f"Unsupported Gaussian noise spatial support '{support}'. Expected 'full_image'."
        )

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean, scale=std, size=arr.shape)
    out = np.clip(np.rint(arr.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    return out


def apply_randblend_to_array(
    arr: np.ndarray,
    reference_arr: np.ndarray,
    blend_alpha: float = DEFAULT_RANDBLEND_ALPHA,
) -> np.ndarray:
    """Blend an RGB pixel array with a fixed reference image using fixed coefficient alpha."""
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}.")
    if reference_arr.ndim != 3 or reference_arr.shape[2] != 3:
        raise ValueError(
            f"Expected (H, W, 3) RGB reference array, got shape {reference_arr.shape}."
        )
    if not math.isfinite(blend_alpha) or not 0.0 < blend_alpha <= 1.0:
        raise ValueError(f"blend_alpha must be finite and in (0.0, 1.0], got {blend_alpha}.")

    ref = reference_arr
    if ref.shape[:2] != arr.shape[:2]:
        ref_pil = Image.fromarray(ref, mode="RGB").resize(
            (arr.shape[1], arr.shape[0]), resample=Image.Resampling.BILINEAR
        )
        ref = np.array(ref_pil, dtype=np.uint8)

    blended = (1.0 - blend_alpha) * arr.astype(np.float32) + blend_alpha * ref.astype(np.float32)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def apply_trigger_to_pil(
    image: Image.Image,
    trigger_type: str = "checkerboard",
    trigger_size: int = 5,
    position: str = "bottom-right",
    light_value: int = 255,
    dark_value: int = 0,
    experiment_seed: int = 42,
    image_id: str | None = None,
    allowed_patch_sizes: Sequence[int] = DEFAULT_RANDOM_PATCH_SIZES,
    noise_mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN,
    noise_std: float = DEFAULT_GAUSSIAN_NOISE_STD,
    noise_support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    randblend_reference: np.ndarray | Path | None = None,
    randblend_alpha: float = DEFAULT_RANDBLEND_ALPHA,
    randblend_sha256: str | None = None,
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
    arr = np.array(rgb, dtype=np.uint8, copy=True)

    if t_type == "checkerboard":
        x0, y0, x1, y1 = compute_trigger_coordinates(
            width=width,
            height=height,
            trigger_size=trigger_size,
            position=position,
        )
        patch = generate_checkerboard_patch(
            size=trigger_size,
            light_value=light_value,
            dark_value=dark_value,
        )
        arr[y0:y1, x0:x1, :] = patch
        return Image.fromarray(arr, mode="RGB")

    if t_type == "random_patch":
        if image_id is None or not str(image_id).strip():
            raise ValueError("image_id is required for deterministic 'random_patch' trigger.")
        sample_seed = derive_sample_trigger_seed(experiment_seed, str(image_id), t_type)
        patch_size, x0, y0, x1, y1 = sample_random_patch_spec(
            width=width,
            height=height,
            allowed_sizes=allowed_patch_sizes,
            seed=sample_seed,
        )
        patch = generate_checkerboard_patch(
            size=patch_size,
            light_value=light_value,
            dark_value=dark_value,
        )
        arr[y0:y1, x0:x1, :] = patch
        return Image.fromarray(arr, mode="RGB")

    if t_type == "gaussian_noise":
        if image_id is None or not str(image_id).strip():
            raise ValueError("image_id is required for deterministic 'gaussian_noise' trigger.")
        sample_seed = derive_sample_trigger_seed(experiment_seed, str(image_id), t_type)
        noisy_arr = apply_gaussian_noise_to_array(
            arr=arr,
            mean=noise_mean,
            std=noise_std,
            support=noise_support,
            seed=sample_seed,
        )
        return Image.fromarray(noisy_arr, mode="RGB")

    # t_type == "randblend"
    if randblend_reference is None:
        raise ValueError("randblend_reference (ndarray or Path) is required for 'randblend'.")
    if isinstance(randblend_reference, Path):
        ref_arr, _ = load_randblend_reference(
            randblend_reference, expected_sha256=randblend_sha256
        )
    else:
        ref_arr = np.asarray(randblend_reference, dtype=np.uint8)
    blended_arr = apply_randblend_to_array(
        arr=arr,
        reference_arr=ref_arr,
        blend_alpha=randblend_alpha,
    )
    return Image.fromarray(blended_arr, mode="RGB")


def generate_grayscale_checkerboard_patch(
    size: int = 3,
    light_value: int = 255,
    dark_value: int = 0,
) -> np.ndarray:
    """Generate a high-contrast 2D grayscale checkerboard patch of shape (size, size)."""
    if size <= 0:
        raise ValueError(f"Trigger size must be positive, got {size}.")
    if not (0 <= dark_value <= 255 and 0 <= light_value <= 255):
        raise ValueError("Trigger pixel intensities must be in [0, 255].")

    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    mask = ((rows + cols) % 2) == 0

    patch = np.full((size, size), fill_value=dark_value, dtype=np.uint8)
    patch[mask] = light_value
    return patch


def generate_mnist_randblend_reference_pattern(
    width: int = 28,
    height: int = 28,
    ref_seed: int = 2026,
) -> np.ndarray:
    """Generate a deterministic fixed structured+textured grayscale pattern in [0, 255]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Reference dimensions must be positive, got ({width}, {height}).")

    rng = np.random.default_rng(ref_seed)
    uniform_noise = rng.uniform(0.0, 255.0, size=(height, width))

    ys = np.linspace(0.0, 4.0 * np.pi, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 4.0 * np.pi, width, dtype=np.float32)[None, :]
    waves = 127.5 + 127.5 * (0.5 * np.sin(xs + ys) + 0.5 * np.cos(xs - ys))

    combined = 0.55 * waves + 0.45 * uniform_noise
    return np.clip(np.rint(combined), 0, 255).astype(np.uint8)


def load_randblend_reference_grayscale(
    reference_path: Path,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load and checksum-verify a fixed grayscale RandBlend reference pattern."""
    resolved = reference_path.resolve()
    norm_expected = expected_sha256.strip().lower() if expected_sha256 is not None else None
    cache_key = (f"L::{resolved}", norm_expected)
    if cache_key in _RANDBLEND_CACHE:
        cached_arr, cached_sha = _RANDBLEND_CACHE[cache_key]
        return cached_arr.copy(), cached_sha

    actual_sha = compute_file_sha256(resolved)
    if norm_expected is not None and actual_sha != norm_expected:
        raise ValueError(
            f"RandBlend reference SHA-256 mismatch for {resolved}: "
            f"expected {norm_expected}, got {actual_sha}."
        )

    with Image.open(resolved) as img:
        gray = img.convert("L")
        arr = np.array(gray, dtype=np.uint8, copy=True)

    _RANDBLEND_CACHE[cache_key] = (arr.copy(), actual_sha)
    return arr, actual_sha


def apply_grayscale_gaussian_noise(
    arr: np.ndarray,
    mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN,
    std: float = DEFAULT_GAUSSIAN_NOISE_STD,
    support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    seed: int = 42,
) -> np.ndarray:
    """Apply deterministic additive pixel-space Gaussian noise to a 2D grayscale array."""
    if arr.ndim != 2:
        raise ValueError(f"Expected (H, W) grayscale array, got shape {arr.shape}.")
    if not math.isfinite(mean):
        raise ValueError(f"Gaussian noise mean must be finite, got {mean}.")
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"Gaussian noise std must be finite and > 0.0, got {std}.")
    if support.strip().lower() != "full_image":
        raise ValueError(
            f"Unsupported Gaussian noise spatial support '{support}'. Expected 'full_image'."
        )

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean, scale=std, size=arr.shape)
    return np.clip(np.rint(arr.astype(np.float32) + noise), 0, 255).astype(np.uint8)


def apply_grayscale_randblend(
    arr: np.ndarray,
    reference_arr: np.ndarray,
    blend_alpha: float = DEFAULT_RANDBLEND_ALPHA,
) -> np.ndarray:
    """Blend a 2D grayscale pixel array with a fixed grayscale reference using fixed alpha."""
    if arr.ndim != 2:
        raise ValueError(f"Expected (H, W) grayscale array, got shape {arr.shape}.")
    if reference_arr.ndim != 2:
        raise ValueError(f"Expected (H, W) grayscale reference, got shape {reference_arr.shape}.")
    if not math.isfinite(blend_alpha) or not 0.0 < blend_alpha <= 1.0:
        raise ValueError(f"blend_alpha must be finite and in (0.0, 1.0], got {blend_alpha}.")

    ref = reference_arr
    if ref.shape != arr.shape:
        ref_pil = Image.fromarray(ref, mode="L").resize(
            (arr.shape[1], arr.shape[0]), resample=Image.Resampling.BILINEAR
        )
        ref = np.array(ref_pil, dtype=np.uint8)

    blended = (1.0 - blend_alpha) * arr.astype(np.float32) + blend_alpha * ref.astype(np.float32)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def apply_trigger_to_pil_grayscale(
    image: Image.Image,
    trigger_type: str = "checkerboard",
    trigger_size: int = 3,
    position: str = "bottom-right",
    light_value: int = 255,
    dark_value: int = 0,
    experiment_seed: int = 42,
    image_id: str | None = None,
    allowed_patch_sizes: Sequence[int] = (2, 3, 4),
    noise_mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN,
    noise_std: float = DEFAULT_GAUSSIAN_NOISE_STD,
    noise_support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    randblend_reference: np.ndarray | Path | None = None,
    randblend_alpha: float = DEFAULT_RANDBLEND_ALPHA,
    randblend_sha256: str | None = None,
) -> Image.Image:
    """Return a new grayscale ('L') PIL Image with a pixel-space trigger applied cleanly."""
    t_type = trigger_type.strip().lower()
    if t_type not in SUPPORTED_TRIGGER_TYPES:
        raise ValueError(
            f"Unsupported trigger type '{trigger_type}'. "
            f"Expected one of {SUPPORTED_TRIGGER_TYPES}."
        )

    gray = image.convert("L")
    width, height = gray.size
    arr = np.array(gray, dtype=np.uint8, copy=True)

    if t_type == "checkerboard":
        x0, y0, x1, y1 = compute_trigger_coordinates(
            width=width,
            height=height,
            trigger_size=trigger_size,
            position=position,
        )
        patch = generate_grayscale_checkerboard_patch(
            size=trigger_size,
            light_value=light_value,
            dark_value=dark_value,
        )
        arr[y0:y1, x0:x1] = patch
        return Image.fromarray(arr, mode="L")

    if t_type == "random_patch":
        if image_id is None or not str(image_id).strip():
            raise ValueError("image_id is required for deterministic 'random_patch' trigger.")
        sample_seed = derive_sample_trigger_seed(experiment_seed, str(image_id), t_type)
        patch_size, x0, y0, x1, y1 = sample_random_patch_spec(
            width=width,
            height=height,
            allowed_sizes=allowed_patch_sizes,
            seed=sample_seed,
        )
        patch = generate_grayscale_checkerboard_patch(
            size=patch_size,
            light_value=light_value,
            dark_value=dark_value,
        )
        arr[y0:y1, x0:x1] = patch
        return Image.fromarray(arr, mode="L")

    if t_type == "gaussian_noise":
        if image_id is None or not str(image_id).strip():
            raise ValueError("image_id is required for deterministic 'gaussian_noise' trigger.")
        sample_seed = derive_sample_trigger_seed(experiment_seed, str(image_id), t_type)
        noisy = apply_grayscale_gaussian_noise(
            arr=arr,
            mean=noise_mean,
            std=noise_std,
            support=noise_support,
            seed=sample_seed,
        )
        return Image.fromarray(noisy, mode="L")

    if randblend_reference is None:
        raise ValueError("randblend_reference (ndarray or Path) is required for 'randblend'.")
    if isinstance(randblend_reference, Path):
        ref_arr, _ = load_randblend_reference_grayscale(
            randblend_reference, expected_sha256=randblend_sha256
        )
    else:
        ref_arr = np.asarray(randblend_reference, dtype=np.uint8)
    blended = apply_grayscale_randblend(
        arr=arr,
        reference_arr=ref_arr,
        blend_alpha=randblend_alpha,
    )
    return Image.fromarray(blended, mode="L")
