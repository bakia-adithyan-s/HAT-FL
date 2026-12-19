"""Redesigned Milestone 3 six-family grayscale attack suite for MNIST (18 conditions).

Families implemented for native 28x28 grayscale images:
  1. checkerboard : Fixed 3x3 alternating 255/0 bottom-right patch.
  2. random_patch : Deterministic per-sample checkerboard patch in {2,3,4}, random position.
  3. noise        : Deterministic per-sample full-image Gaussian N(0, 25^2), clipped [0, 255].
  4. randblend    : Fixed checksum-verified 28x28 reference alpha-blend (alpha=0.20).
  5. wanet        : Nguyen & Tran (ICLR 2021) deterministic bicubic warping grid (pure warping
                    trigger mode; cross-trigger noise-mode augmentation intentionally omitted).
  6. sig          : Barni et al. (ICIP 2019) sinusoidal signal ramp (evaluated under standardized
                    dirty-label non-target poisoning for controlled 6-family comparison).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from hatfl.attacks.triggers import (
    apply_grayscale_gaussian_noise,
    apply_grayscale_randblend,
    compute_trigger_coordinates,
    derive_sample_trigger_seed,
    generate_grayscale_checkerboard_patch,
    load_randblend_reference_grayscale,
    sample_random_patch_spec,
)
from hatfl.data.common import build_label_mapping
from hatfl.data.mnist import MNIST_CLASSES, build_mnist_eval_transforms
from hatfl.utils.experiment_config import (
    validate_malicious_client_ids,
    validate_target_class,
)
from hatfl.utils.paths import ProjectPaths, get_paths

SIX_ATTACK_FAMILIES: tuple[str, ...] = (
    "checkerboard",
    "random_patch",
    "noise",
    "randblend",
    "wanet",
    "sig",
)
SUPPORTED_M3_MODES: tuple[str, ...] = ("clean", "data_only", "joint")
ALL_M3_CONDITIONS: tuple[str, ...] = (
    "C1", "C2", "C3", "C4", "C5", "C6",
    "A1", "A2", "A3", "A4", "A5", "A6",
    "J1", "J2", "J3", "J4", "J5", "J6",
)


def build_wanet_warping_grid(
    height: int = 28,
    width: int = 28,
    k: int = 4,
    s: float = 1.0,
    grid_rescale: float = 1.0,
    seed: int = 42,
) -> torch.Tensor:
    """Build a deterministic WaNet sampling grid of shape (1, H, W, 2) in [-1, 1].

    Follows Nguyen & Tran (ICLR 2021):
      ins = U(-1, 1)^{1 x 2 x k x k}
      ins = ins / mean(|ins|)
      noise_grid = bicubic_upsample(ins, size=(H, W))
      grid = clamp((identity_grid + s * noise_grid / H) * grid_rescale, -1, 1)
    """
    if height <= 1 or width <= 1:
        raise ValueError(f"WaNet dimensions must be > 1, got ({height}, {width}).")
    if k <= 1 or k > min(height, width):
        raise ValueError(f"WaNet grid size k must be in [2, {min(height, width)}], got {k}.")
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"WaNet strength s must be finite and > 0, got {s}.")
    if not math.isfinite(grid_rescale) or grid_rescale <= 0.0:
        raise ValueError(f"WaNet grid_rescale must be finite and > 0, got {grid_rescale}.")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    ins = torch.rand((1, 2, k, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    ins = ins / torch.mean(torch.abs(ins))
    noise_grid = (
        F.interpolate(ins, size=(height, width), mode="bicubic", align_corners=True)
        .permute(0, 2, 3, 1)
    )

    ys = torch.linspace(-1.0, 1.0, height, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, width, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    identity_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

    warping_grid = (identity_grid + s * noise_grid / float(height)) * float(grid_rescale)
    return torch.clamp(warping_grid, -1.0, 1.0)


def apply_wanet_to_array(
    arr: np.ndarray,
    warping_grid: torch.Tensor,
    padding_mode: str = "border",
) -> np.ndarray:
    """Apply a precomputed WaNet warping grid to a 2D grayscale uint8 (H, W) array."""
    if arr.ndim != 2:
        raise ValueError(f"Expected (H, W) grayscale array, got shape {arr.shape}.")
    h, w = arr.shape
    if tuple(warping_grid.shape) != (1, h, w, 2):
        raise ValueError(
            f"WaNet grid shape mismatch: expected (1, {h}, {w}, 2), "
            f"got {tuple(warping_grid.shape)}."
        )
    if padding_mode not in {"zeros", "border", "reflection"}:
        raise ValueError(f"Unsupported WaNet padding_mode '{padding_mode}'.")

    img_t = torch.from_numpy(arr.astype(np.float32, copy=True)).unsqueeze(0).unsqueeze(0)
    warped = F.grid_sample(
        img_t,
        warping_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )
    out = warped.squeeze(0).squeeze(0).numpy()
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def generate_sig_pattern(
    height: int = 28,
    width: int = 28,
    amplitude: float = 20.0,
    frequency: float = 6.0,
    phase: float = 0.0,
    direction: str = "horizontal",
    region: str | Sequence[int] = "full_image",
) -> np.ndarray:
    """Generate a 2D float32 SIG sinusoidal perturbation pattern (Barni et al., ICIP 2019)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid SIG dimensions ({height}, {width}).")
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"SIG amplitude must be finite and > 0, got {amplitude}.")
    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError(f"SIG frequency must be finite and > 0, got {frequency}.")
    if not math.isfinite(phase):
        raise ValueError(f"SIG phase must be finite, got {phase}.")

    dir_norm = direction.strip().lower()
    if dir_norm == "horizontal":
        coords = np.arange(width, dtype=np.float32)
        wave_1d = amplitude * np.sin(2.0 * np.pi * frequency * coords / float(width) + phase)
        full_wave = np.tile(wave_1d[None, :], (height, 1))
    elif dir_norm == "vertical":
        coords = np.arange(height, dtype=np.float32)
        wave_1d = amplitude * np.sin(2.0 * np.pi * frequency * coords / float(height) + phase)
        full_wave = np.tile(wave_1d[:, None], (1, width))
    else:
        raise ValueError(
            f"Unsupported SIG direction '{direction}'. Use 'horizontal' or 'vertical'."
        )

    if isinstance(region, str):
        if region.strip().lower() != "full_image":
            raise ValueError(
                f"Unsupported SIG region '{region}'. Use 'full_image' or [y0,y1,x0,x1]."
            )
        return full_wave.astype(np.float32)

    if len(region) != 4:
        raise ValueError("Custom SIG region must be [y0, y1, x0, x1].")
    y0, y1, x0, x1 = (int(v) for v in region)
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValueError(f"SIG region {[y0, y1, x0, x1]} out of bounds for ({height}, {width}).")
    masked = np.zeros((height, width), dtype=np.float32)
    masked[y0:y1, x0:x1] = full_wave[y0:y1, x0:x1]
    return masked


def apply_sig_to_array(
    arr: np.ndarray,
    sig_pattern: np.ndarray,
    clip_min: int = 0,
    clip_max: int = 255,
) -> np.ndarray:
    """Add a precomputed float32 SIG sinusoidal ramp to a 2D grayscale array and clip."""
    if arr.ndim != 2:
        raise ValueError(f"Expected (H, W) grayscale array, got shape {arr.shape}.")
    if sig_pattern.shape != arr.shape:
        raise ValueError(
            f"SIG pattern shape mismatch: expected {arr.shape}, got {sig_pattern.shape}."
        )
    if not (0 <= clip_min < clip_max <= 255):
        raise ValueError(f"Invalid clip bounds [{clip_min}, {clip_max}].")
    perturbed = arr.astype(np.float32) + sig_pattern.astype(np.float32)
    return np.clip(np.rint(perturbed), clip_min, clip_max).astype(np.uint8)


@dataclass(frozen=True)
class M3ConditionSpec:
    """Validated specification for one of the 18 Milestone 3 experimental conditions."""

    condition_id: str
    run_name: str
    trigger_family: str
    mode: str
    target_class: str
    target_label_idx: int
    class_names: tuple[str, ...]
    image_size: int
    fl_seed: int
    partition_seed: int
    attack_seed: int
    trigger_seed: int
    num_clients: int
    num_rounds: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    dirichlet_alpha: float
    start_round: int
    malicious_client_ids: tuple[int, ...]
    poison_rate: float
    poison_over_all_samples: bool
    model_update_scale: float
    scale_buffers: bool
    clamp_running_var: bool
    trigger_params: dict[str, Any]
    save_tensors_client_ids: tuple[int, ...]

    @property
    def data_poisoning_enabled(self) -> bool:
        return self.mode in {"data_only", "joint"}

    @property
    def model_poisoning_enabled(self) -> bool:
        return self.mode == "joint"

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "run_name": self.run_name,
            "trigger_family": self.trigger_family,
            "mode": self.mode,
            "target_class": self.target_class,
            "target_label_idx": self.target_label_idx,
            "class_names": list(self.class_names),
            "image_size": self.image_size,
            "fl_seed": self.fl_seed,
            "partition_seed": self.partition_seed,
            "attack_seed": self.attack_seed,
            "trigger_seed": self.trigger_seed,
            "num_clients": self.num_clients,
            "num_rounds": self.num_rounds,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "dirichlet_alpha": self.dirichlet_alpha,
            "start_round": self.start_round,
            "malicious_client_ids": list(self.malicious_client_ids),
            "poison_rate": self.poison_rate,
            "poison_over_all_samples": self.poison_over_all_samples,
            "model_update_scale": self.model_update_scale,
            "scale_buffers": self.scale_buffers,
            "clamp_running_var": self.clamp_running_var,
            "data_poisoning_enabled": self.data_poisoning_enabled,
            "model_poisoning_enabled": self.model_poisoning_enabled,
            "trigger_params": self.trigger_params,
            "save_tensors_client_ids": list(self.save_tensors_client_ids),
        }


def resolve_m3_condition(
    raw_cfg: Mapping[str, Any],
    condition_id: str,
    *,
    num_clients_override: int | None = None,
    num_rounds_override: int | None = None,
    malicious_ids_override: Sequence[int] | None = None,
    run_name_override: str | None = None,
    project_root: Path | None = None,
) -> M3ConditionSpec:
    """Resolve and strictly validate one condition (C1..C6, A1..A6, J1..J6) from YAML."""
    cid_key = condition_id.strip().upper()
    conds = raw_cfg.get("conditions", {})
    if cid_key not in conds:
        raise ValueError(
            f"Unknown condition '{condition_id}'. Expected one of {ALL_M3_CONDITIONS}."
        )
    entry = conds[cid_key]
    common = raw_cfg["common"]
    triggers = raw_cfg["triggers"]

    family = str(entry["trigger_family"]).strip().lower()
    if family not in SIX_ATTACK_FAMILIES:
        raise ValueError(f"Unsupported trigger_family '{family}'.")
    mode = str(entry["mode"]).strip().lower()
    if mode not in SUPPORTED_M3_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected {SUPPORTED_M3_MODES}.")

    class_names = tuple(str(c) for c in common.get("class_names", MNIST_CLASSES))
    target_class = str(common["target_class"])
    target_idx = validate_target_class(target_class, class_names)

    if num_clients_override is not None:
        num_clients = int(num_clients_override)
    elif "num_clients" in common and common["num_clients"] is not None:
        num_clients = int(common["num_clients"])
    else:
        raise ValueError(
            "Missing 'num_clients'. Resolve config via "
            "resolve_effective_m3_six_attacks_config() first."
        )
    if num_rounds_override is not None:
        num_rounds = int(num_rounds_override)
    elif "num_rounds" in common and common["num_rounds"] is not None:
        num_rounds = int(common["num_rounds"])
    else:
        raise ValueError(
            "Missing 'num_rounds'. Resolve config via "
            "resolve_effective_m3_six_attacks_config() first."
        )
    if mode == "clean":
        malicious_ids: tuple[int, ...] = ()
        poison_rate = 0.0
        scale = 1.0
    else:
        raw_mal = (
            list(malicious_ids_override)
            if malicious_ids_override is not None
            else list(common["malicious_client_ids"])
        )
        malicious_ids = validate_malicious_client_ids(raw_mal, num_clients)
        poison_rate = float(common.get("poison_rate", 0.10))
        scale = float(common.get("model_update_scale", 2.0)) if mode == "joint" else 1.0

    trig_params = dict(triggers[family])
    # Resolve & verify RandBlend reference path/checksum eagerly
    if family == "randblend":
        ref_path = Path(trig_params["reference_path"])
        if not ref_path.is_absolute():
            base = project_root if project_root is not None else get_paths().project_root
            ref_path = (base / ref_path).resolve()
        _, verified_sha = load_randblend_reference_grayscale(
            ref_path, expected_sha256=trig_params.get("reference_sha256")
        )
        trig_params["resolved_reference_path"] = str(ref_path)
        trig_params["reference_sha256"] = verified_sha

    run_name = run_name_override if run_name_override is not None else str(entry["run_name"])
    return M3ConditionSpec(
        condition_id=cid_key,
        run_name=run_name,
        trigger_family=family,
        mode=mode,
        target_class=target_class,
        target_label_idx=target_idx,
        class_names=class_names,
        image_size=int(common.get("image_size", 28)),
        fl_seed=int(common.get("fl_seed", 42)),
        partition_seed=int(common.get("partition_seed", 42)),
        attack_seed=int(common.get("attack_seed", 42)),
        trigger_seed=int(common.get("trigger_seed", 42)),
        num_clients=num_clients,
        num_rounds=num_rounds,
        local_epochs=int(common.get("local_epochs", 1)),
        batch_size=int(common.get("batch_size", 32)),
        learning_rate=float(common.get("learning_rate", 0.0003)),
        weight_decay=float(common.get("weight_decay", 0.0001)),
        optimizer=str(common.get("optimizer", "adamw")),
        dirichlet_alpha=float(common.get("dirichlet_alpha", 0.5)),
        start_round=int(common.get("start_round", 1)),
        malicious_client_ids=malicious_ids,
        poison_rate=poison_rate,
        poison_over_all_samples=bool(common.get("poison_over_all_samples", False)),
        model_update_scale=scale,
        scale_buffers=bool(common.get("scale_buffers", False)),
        clamp_running_var=bool(common.get("clamp_running_var", True)),
        trigger_params=trig_params,
        save_tensors_client_ids=tuple(int(c) for c in common.get("save_tensors_client_ids", [0])),
    )


class GrayscaleTriggerApplier:
    """Reusable deterministic pixel-space trigger applier for all 6 MNIST M3 families."""

    def __init__(
        self,
        trigger_family: str,
        trigger_params: Mapping[str, Any],
        trigger_seed: int = 42,
        image_size: int = 28,
        project_root: Path | None = None,
    ) -> None:
        family = trigger_family.strip().lower()
        if family not in SIX_ATTACK_FAMILIES:
            raise ValueError(f"Unsupported trigger_family '{trigger_family}'.")
        self.family = family
        self.params = dict(trigger_params)
        self.trigger_seed = int(trigger_seed)
        self.image_size = int(image_size)

        self._randblend_ref: np.ndarray | None = None
        self._wanet_grid: torch.Tensor | None = None
        self._sig_pattern: np.ndarray | None = None

        if self.family == "randblend":
            raw_path = self.params.get("resolved_reference_path") or self.params["reference_path"]
            ref_path = Path(raw_path)
            if not ref_path.is_absolute():
                base = project_root if project_root is not None else get_paths().project_root
                ref_path = (base / ref_path).resolve()
            self._randblend_ref, _ = load_randblend_reference_grayscale(
                ref_path, expected_sha256=self.params.get("reference_sha256")
            )
        elif self.family == "wanet":
            self._wanet_grid = build_wanet_warping_grid(
                height=self.image_size,
                width=self.image_size,
                k=int(self.params.get("k", 4)),
                s=float(self.params.get("s", 1.0)),
                grid_rescale=float(self.params.get("grid_rescale", 1.0)),
                seed=int(self.params.get("grid_seed", 42)),
            )
        elif self.family == "sig":
            self._sig_pattern = generate_sig_pattern(
                height=self.image_size,
                width=self.image_size,
                amplitude=float(self.params.get("amplitude", 20.0)),
                frequency=float(self.params.get("frequency", 6.0)),
                phase=float(self.params.get("phase", 0.0)),
                direction=str(self.params.get("direction", "horizontal")),
                region=self.params.get("region", "full_image"),
            )

    def apply_array(self, image_arr: np.ndarray, sample_id: str) -> np.ndarray:
        """Return a new uint8 (H, W) array with the configured trigger applied cleanly."""
        if image_arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale array, got shape {image_arr.shape}.")
        arr = np.array(image_arr, dtype=np.uint8, copy=True)
        h, w = arr.shape

        if self.family == "checkerboard":
            size = int(self.params.get("trigger_size", 3))
            pos = str(self.params.get("position", "bottom-right"))
            light = int(self.params.get("light_value", 255))
            dark = int(self.params.get("dark_value", 0))
            x0, y0, x1, y1 = compute_trigger_coordinates(w, h, size, pos)
            arr[y0:y1, x0:x1] = generate_grayscale_checkerboard_patch(size, light, dark)
            return arr

        if self.family == "random_patch":
            sizes = tuple(int(s) for s in self.params.get("allowed_sizes", (2, 3, 4)))
            light = int(self.params.get("light_value", 255))
            dark = int(self.params.get("dark_value", 0))
            s_seed = derive_sample_trigger_seed(self.trigger_seed, sample_id, self.family)
            patch_size, x0, y0, x1, y1 = sample_random_patch_spec(w, h, sizes, s_seed)
            arr[y0:y1, x0:x1] = generate_grayscale_checkerboard_patch(patch_size, light, dark)
            return arr

        if self.family == "noise":
            s_seed = derive_sample_trigger_seed(self.trigger_seed, sample_id, self.family)
            return apply_grayscale_gaussian_noise(
                arr,
                mean=float(self.params.get("mean", 0.0)),
                std=float(self.params.get("std", 25.0)),
                support=str(self.params.get("spatial_support", "full_image")),
                seed=s_seed,
            )

        if self.family == "randblend":
            assert self._randblend_ref is not None
            return apply_grayscale_randblend(
                arr,
                reference_arr=self._randblend_ref,
                blend_alpha=float(self.params.get("blend_alpha", 0.20)),
            )

        if self.family == "wanet":
            assert self._wanet_grid is not None
            return apply_wanet_to_array(
                arr,
                warping_grid=self._wanet_grid,
                padding_mode=str(self.params.get("padding_mode", "border")),
            )

        assert self._sig_pattern is not None
        return apply_sig_to_array(
            arr,
            sig_pattern=self._sig_pattern,
            clip_min=int(self.params.get("clip_min", 0)),
            clip_max=int(self.params.get("clip_max", 255)),
        )


class MNISTSixAttackDataset(Dataset[Any]):
    """MNIST Dataset supporting all 6 redesigned M3 trigger families and clean pairing."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        sample_ids: Sequence[str],
        trigger_family: str,
        trigger_params: Mapping[str, Any],
        class_names: Sequence[str] = MNIST_CLASSES,
        poison_indices: Sequence[int] = (),
        target_class: str = "0",
        replace_labels: bool = True,
        trigger_seed: int = 42,
        paths: ProjectPaths | None = None,
    ) -> None:
        if images.ndim != 3:
            raise ValueError(f"Expected (N, H, W) grayscale images, got shape {images.shape}.")
        if len(images) != len(labels) or len(images) != len(sample_ids):
            raise ValueError("images, labels, and sample_ids must have equal length.")

        self.images = images
        self.sample_ids = [str(s) for s in sample_ids]
        self.original_targets = [int(y) for y in labels]
        self.class_names = tuple(str(c) for c in class_names)
        self.class_to_idx, _ = build_label_mapping(self.class_names)
        if target_class not in self.class_to_idx:
            raise ValueError(f"target_class '{target_class}' not in {self.class_names}.")
        self.target_label_idx = self.class_to_idx[target_class]

        self.poison_indices: set[int] = {int(i) for i in poison_indices}
        for idx in self.poison_indices:
            if not 0 <= idx < len(self.images):
                raise IndexError(f"Poison index {idx} out of range for length {len(self.images)}.")

        self.replace_labels = replace_labels
        self.effective_targets = list(self.original_targets)
        self.num_label_flipped = 0
        if self.replace_labels:
            for idx in self.poison_indices:
                if self.effective_targets[idx] != self.target_label_idx:
                    self.num_label_flipped += 1
                self.effective_targets[idx] = self.target_label_idx

        img_size = int(images.shape[1]) if len(images) > 0 else 28
        proj_root = (paths.project_root if paths is not None else get_paths().project_root)
        self.applier = GrayscaleTriggerApplier(
            trigger_family=trigger_family,
            trigger_params=trigger_params,
            trigger_seed=trigger_seed,
            image_size=img_size,
            project_root=proj_root,
        )
        self.transform = build_mnist_eval_transforms()

    @property
    def num_poisoned(self) -> int:
        return len(self.poison_indices)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        arr = self.images[index]
        if index in self.poison_indices:
            arr = self.applier.apply_array(arr, self.sample_ids[index])
        pil_img = Image.fromarray(arr, mode="L")
        return self.transform(pil_img), self.effective_targets[index]
