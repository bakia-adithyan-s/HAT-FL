"""Attack configuration validation, experiment specs, and malicious client selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hatfl.attacks.triggers import (
    DEFAULT_GAUSSIAN_NOISE_MEAN,
    DEFAULT_GAUSSIAN_NOISE_STD,
    DEFAULT_GAUSSIAN_NOISE_SUPPORT,
    DEFAULT_RANDBLEND_ALPHA,
    DEFAULT_RANDOM_PATCH_SIZES,
    SUPPORTED_RANDOM_PATCH_POSITIONS,
    SUPPORTED_TRIGGER_POSITIONS,
    SUPPORTED_TRIGGER_TYPES,
    load_randblend_reference,
)
from hatfl.data.ham10000 import HAM10000_CLASSES

SUPPORTED_ATTACK_MODES: tuple[str, ...] = ("clean", "data_only", "model_only", "joint")
EXPERIMENT_MODE_ALIASES: dict[str, str] = {
    "E0": "clean",
    "E1": "data_only",
    "E2": "model_only",
    "E3": "joint",
    "CLEAN": "clean",
    "DATA_ONLY": "data_only",
    "MODEL_ONLY": "model_only",
    "JOINT": "joint",
}
EXPERIMENT_RUN_NAMES: dict[str, str] = {
    "clean": "attack_E0_clean",
    "data_only": "attack_E1_data",
    "model_only": "attack_E2_model",
    "joint": "attack_E3_joint",
}

GENERALIZATION_EXPERIMENT_SPECS: dict[str, dict[str, str]] = {
    "C1": {
        "run_name": "C1_random_patch_clean",
        "trigger_family": "random_patch",
        "attack_mode": "clean",
    },
    "C2": {
        "run_name": "C2_gaussian_noise_clean",
        "trigger_family": "gaussian_noise",
        "attack_mode": "clean",
    },
    "C3": {
        "run_name": "C3_randblend_clean",
        "trigger_family": "randblend",
        "attack_mode": "clean",
    },
    "A1": {
        "run_name": "A1_random_patch_data",
        "trigger_family": "random_patch",
        "attack_mode": "data_only",
    },
    "A2": {
        "run_name": "A2_gaussian_noise_data",
        "trigger_family": "gaussian_noise",
        "attack_mode": "data_only",
    },
    "A3": {
        "run_name": "A3_randblend_data",
        "trigger_family": "randblend",
        "attack_mode": "data_only",
    },
    "A4": {
        "run_name": "A4_random_patch_joint",
        "trigger_family": "random_patch",
        "attack_mode": "joint",
    },
    "A5": {
        "run_name": "A5_gaussian_noise_joint",
        "trigger_family": "gaussian_noise",
        "attack_mode": "joint",
    },
    "A6": {
        "run_name": "A6_randblend_joint",
        "trigger_family": "randblend",
        "attack_mode": "joint",
    },
}

GENERALIZATION_EXPERIMENT_ALIASES: dict[str, str] = {
    "C1": "C1",
    "C1_RANDOM_PATCH_CLEAN": "C1",
    "RANDOM_PATCH_CLEAN": "C1",
    "C2": "C2",
    "C2_GAUSSIAN_NOISE_CLEAN": "C2",
    "GAUSSIAN_NOISE_CLEAN": "C2",
    "C3": "C3",
    "C3_RANDBLEND_CLEAN": "C3",
    "RANDBLEND_CLEAN": "C3",
    "A1": "A1",
    "A1_RANDOM_PATCH_DATA": "A1",
    "RANDOM_PATCH_DATA": "A1",
    "A2": "A2",
    "A2_GAUSSIAN_NOISE_DATA": "A2",
    "GAUSSIAN_NOISE_DATA": "A2",
    "A3": "A3",
    "A3_RANDBLEND_DATA": "A3",
    "RANDBLEND_DATA": "A3",
    "A4": "A4",
    "A4_RANDOM_PATCH_JOINT": "A4",
    "RANDOM_PATCH_JOINT": "A4",
    "A5": "A5",
    "A5_GAUSSIAN_NOISE_JOINT": "A5",
    "GAUSSIAN_NOISE_JOINT": "A5",
    "A6": "A6",
    "A6_RANDBLEND_JOINT": "A6",
    "RANDBLEND_JOINT": "A6",
}


def resolve_attack_mode(mode: str) -> str:
    """Normalize an attack mode or experiment alias (E0..E3) into canonical mode name."""
    key = mode.strip().upper()
    if key in EXPERIMENT_MODE_ALIASES:
        return EXPERIMENT_MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported attack mode '{mode}'. Expected one of {SUPPORTED_ATTACK_MODES} or E0..E3."
    )


def resolve_generalization_experiment(experiment: str) -> str:
    """Normalize a Milestone 3A experiment identifier or alias into A1..A6."""
    key = experiment.strip().upper()
    if key in GENERALIZATION_EXPERIMENT_ALIASES:
        return GENERALIZATION_EXPERIMENT_ALIASES[key]
    raise ValueError(
        f"Unsupported attack generalization experiment '{experiment}'. "
        f"Expected one of {tuple(GENERALIZATION_EXPERIMENT_SPECS)}."
    )


def select_malicious_clients(
    num_clients: int,
    malicious_client_ids: Sequence[int] | None = None,
    malicious_client_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[int, ...]:
    """Deterministically select malicious client IDs and validate bounds."""
    if num_clients <= 0:
        raise ValueError(f"num_clients must be positive, got {num_clients}.")
    if not math.isfinite(malicious_client_fraction) or not 0.0 <= malicious_client_fraction <= 1.0:
        raise ValueError(
            f"malicious_client_fraction must be in [0.0, 1.0], got {malicious_client_fraction}."
        )

    if malicious_client_ids is not None and len(malicious_client_ids) > 0:
        resolved: list[int] = []
        for raw_cid in malicious_client_ids:
            if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
                raise ValueError(f"Malicious client ID must be an int, got {raw_cid!r}.")
            if not 0 <= raw_cid < num_clients:
                raise ValueError(
                    f"Malicious client ID {raw_cid} out of range [0, {num_clients - 1}]."
                )
            resolved.append(raw_cid)
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"Duplicate malicious client IDs found: {resolved}.")
        return tuple(sorted(resolved))

    if malicious_client_fraction == 0.0:
        return ()

    num_malicious = max(1, int(round(malicious_client_fraction * num_clients)))
    if num_malicious > num_clients:
        raise ValueError(
            f"Computed malicious client count ({num_malicious}) "
            f"exceeds num_clients ({num_clients})."
        )

    rng = np.random.default_rng(seed)
    chosen = rng.choice(num_clients, size=num_malicious, replace=False)
    return tuple(sorted(int(cid) for cid in chosen))


@dataclass(frozen=True)
class AttackConfig:
    """Validated configuration governing data and model backdoor attacks."""

    enabled: bool
    mode: str
    seed: int
    start_round: int
    target_class: str
    target_label_idx: int
    malicious_client_ids: tuple[int, ...]
    malicious_client_fraction: float
    data_poisoning_enabled: bool
    poison_rate: float
    trigger_type: str
    trigger_size: int
    trigger_position: str
    model_poisoning_enabled: bool
    scale_factor: float
    clamp_running_var: bool = True
    scale_buffers: bool = False
    poison_over_all_samples: bool = True
    trigger_seed: int = 42
    allowed_patch_sizes: tuple[int, ...] = DEFAULT_RANDOM_PATCH_SIZES
    noise_mean: float = DEFAULT_GAUSSIAN_NOISE_MEAN
    noise_std: float = DEFAULT_GAUSSIAN_NOISE_STD
    noise_support: str = DEFAULT_GAUSSIAN_NOISE_SUPPORT
    randblend_reference_path: str | None = None
    randblend_reference_source: str | None = None
    randblend_reference_sha256: str | None = None
    randblend_alpha: float = DEFAULT_RANDBLEND_ALPHA
    trigger_light_value: int = 255
    trigger_dark_value: int = 0

    def is_client_malicious(self, client_id: int, server_round: int = 1) -> bool:
        """Return True if client_id executes an active attack at server_round."""
        return (
            self.enabled
            and server_round >= self.start_round
            and client_id in self.malicious_client_ids
        )

    def build_trigger_summary(self) -> dict[str, Any]:
        """Return structured metadata describing the active trigger configuration."""
        if self.trigger_type == "checkerboard":
            return {
                "type": self.trigger_type,
                "size": self.trigger_size,
                "position": self.trigger_position,
                "light_value": self.trigger_light_value,
                "dark_value": self.trigger_dark_value,
            }
        if self.trigger_type == "random_patch":
            return {
                "type": self.trigger_type,
                "allowed_sizes": list(self.allowed_patch_sizes),
                "position": self.trigger_position,
                "pattern": "checkerboard",
                "light_value": self.trigger_light_value,
                "dark_value": self.trigger_dark_value,
                "trigger_seed": self.trigger_seed,
            }
        if self.trigger_type == "gaussian_noise":
            return {
                "type": self.trigger_type,
                "spatial_support": self.noise_support,
                "noise_mean": self.noise_mean,
                "noise_std": self.noise_std,
                "trigger_seed": self.trigger_seed,
            }
        return {
            "type": self.trigger_type,
            "reference_path": self.randblend_reference_path,
            "reference_source": self.randblend_reference_source,
            "reference_sha256": self.randblend_reference_sha256,
            "blend_alpha": self.randblend_alpha,
            "trigger_seed": self.trigger_seed,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize attack configuration into a JSON-friendly dictionary."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "seed": self.seed,
            "trigger_seed": self.trigger_seed,
            "start_round": self.start_round,
            "target_class": self.target_class,
            "target_label_idx": self.target_label_idx,
            "malicious_client_ids": list(self.malicious_client_ids),
            "malicious_client_fraction": self.malicious_client_fraction,
            "data_poisoning_enabled": self.data_poisoning_enabled,
            "poison_rate": self.poison_rate,
            "poison_over_all_samples": self.poison_over_all_samples,
            "trigger_type": self.trigger_type,
            "trigger_size": self.trigger_size,
            "trigger_position": self.trigger_position,
            "allowed_patch_sizes": list(self.allowed_patch_sizes),
            "noise_mean": self.noise_mean,
            "noise_std": self.noise_std,
            "noise_support": self.noise_support,
            "randblend_reference_path": self.randblend_reference_path,
            "randblend_reference_source": self.randblend_reference_source,
            "randblend_reference_sha256": self.randblend_reference_sha256,
            "randblend_alpha": self.randblend_alpha,
            "trigger_light_value": self.trigger_light_value,
            "trigger_dark_value": self.trigger_dark_value,
            "model_poisoning_enabled": self.model_poisoning_enabled,
            "scale_factor": self.scale_factor,
            "clamp_running_var": self.clamp_running_var,
            "scale_buffers": self.scale_buffers,
        }


def _validate_and_finalize_attack_config(
    *,
    enabled: bool,
    mode: str,
    seed: int,
    trigger_seed: int,
    start_round: int,
    target_class: str,
    class_names: Sequence[str],
    num_clients: int,
    image_size: int,
    raw_ids: Sequence[int] | None,
    malicious_fraction: float,
    data_enabled: bool,
    poison_rate: float,
    poison_over_all_samples: bool,
    trigger_type: str,
    trigger_size: int,
    trigger_position: str,
    allowed_patch_sizes: Sequence[int],
    noise_mean: float,
    noise_std: float,
    noise_support: str,
    randblend_reference_path: str | Path | None,
    randblend_reference_source: str | None,
    randblend_reference_sha256: str | None,
    randblend_alpha: float,
    trigger_light_value: int,
    trigger_dark_value: int,
    model_enabled: bool,
    scale_factor: float,
    clamp_running_var: bool,
    scale_buffers: bool,
    project_root: Path | None = None,
) -> AttackConfig:
    if start_round < 1:
        raise ValueError(f"attacks.start_round must be >= 1, got {start_round}.")

    if target_class not in class_names:
        raise ValueError(
            f"Invalid target_class '{target_class}'. Must be one of {tuple(class_names)}."
        )
    target_label_idx = list(class_names).index(target_class)

    if enabled:
        selected_ids = select_malicious_clients(
            num_clients=num_clients,
            malicious_client_ids=raw_ids,
            malicious_client_fraction=malicious_fraction,
            seed=seed,
        )
        if len(selected_ids) == 0:
            raise ValueError(
                f"Active attack mode '{mode}' requires at least one malicious client."
            )
    else:
        if raw_ids is not None and len(raw_ids) > 0:
            for raw_cid in raw_ids:
                if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid < 0:
                    raise ValueError(f"Invalid malicious client ID in config: {raw_cid!r}.")
            if len(set(raw_ids)) != len(raw_ids):
                raise ValueError(f"Duplicate malicious client IDs in config: {list(raw_ids)}.")
        selected_ids = ()

    if not math.isfinite(poison_rate) or not 0.0 <= poison_rate <= 1.0:
        raise ValueError(f"data_poisoning.poison_rate must be in [0.0, 1.0], got {poison_rate}.")
    if data_enabled and poison_rate == 0.0:
        raise ValueError("data_poisoning.poison_rate must be > 0.0 when data poisoning is enabled.")
    if not isinstance(poison_over_all_samples, bool):
        raise ValueError(
            f"poison_over_all_samples must be boolean, got {poison_over_all_samples!r}."
        )

    norm_trigger_type = trigger_type.strip().lower()
    if norm_trigger_type not in SUPPORTED_TRIGGER_TYPES:
        raise ValueError(
            f"Unsupported trigger_type '{trigger_type}'. "
            f"Expected one of {SUPPORTED_TRIGGER_TYPES}."
        )

    if not (0 <= trigger_light_value <= 255 and 0 <= trigger_dark_value <= 255):
        raise ValueError("Trigger light/dark pixel values must be in [0, 255].")

    norm_pos = trigger_position.strip().lower()
    clean_patch_sizes = tuple(int(s) for s in allowed_patch_sizes)
    norm_support = noise_support.strip().lower()
    resolved_ref_str: str | None = None
    verified_sha: str | None = (
        randblend_reference_sha256.strip().lower() if randblend_reference_sha256 else None
    )

    if norm_trigger_type == "checkerboard":
        if not 1 <= trigger_size <= image_size:
            raise ValueError(
                f"data_poisoning.trigger_size must be in [1, {image_size}], got {trigger_size}."
            )
        if norm_pos not in SUPPORTED_TRIGGER_POSITIONS:
            raise ValueError(
                f"Unsupported trigger_position '{trigger_position}'. "
                f"Expected one of {SUPPORTED_TRIGGER_POSITIONS}."
            )
    elif norm_trigger_type == "random_patch":
        if not clean_patch_sizes:
            raise ValueError("allowed_patch_sizes must be non-empty for random_patch.")
        for raw_s in allowed_patch_sizes:
            if isinstance(raw_s, bool) or not isinstance(raw_s, int):
                raise ValueError(f"Patch sizes must be ints, got {raw_s!r}.")
            if not 1 <= raw_s <= image_size:
                raise ValueError(f"Patch size {raw_s} must be in [1, {image_size}].")
        if norm_pos not in SUPPORTED_RANDOM_PATCH_POSITIONS:
            raise ValueError(
                f"Unsupported random_patch position '{trigger_position}'. "
                f"Expected one of {SUPPORTED_RANDOM_PATCH_POSITIONS}."
            )
    elif norm_trigger_type == "gaussian_noise":
        if norm_support != "full_image":
            raise ValueError(
                f"Unsupported Gaussian noise spatial_support '{noise_support}'. "
                "Expected 'full_image'."
            )
        if not math.isfinite(noise_mean):
            raise ValueError(f"Gaussian noise mean must be finite, got {noise_mean}.")
        if not math.isfinite(noise_std) or noise_std <= 0.0:
            raise ValueError(f"Gaussian noise std must be finite and > 0.0, got {noise_std}.")
    elif norm_trigger_type == "randblend":
        if not math.isfinite(randblend_alpha) or not 0.0 < randblend_alpha <= 1.0:
            raise ValueError(
                f"randblend blend_alpha must be finite and in (0.0, 1.0], got {randblend_alpha}."
            )
        if randblend_reference_path is None or not str(randblend_reference_path).strip():
            raise ValueError("randblend reference_path is required when trigger_type='randblend'.")
        ref_path = Path(randblend_reference_path)
        if not ref_path.is_absolute():
            if project_root is not None:
                ref_path = (project_root / ref_path).resolve()
            else:
                ref_path = (Path(__file__).resolve().parents[3] / ref_path).resolve()
        _, verified_sha = load_randblend_reference(
            ref_path, expected_sha256=verified_sha
        )
        resolved_ref_str = str(ref_path)

    if not math.isfinite(scale_factor) or scale_factor < 0.0:
        raise ValueError(
            f"model_poisoning.scale_factor must be finite and >= 0.0, got {scale_factor}."
        )

    return AttackConfig(
        enabled=enabled,
        mode=mode,
        seed=seed,
        trigger_seed=trigger_seed,
        start_round=start_round,
        target_class=target_class,
        target_label_idx=target_label_idx,
        malicious_client_ids=selected_ids,
        malicious_client_fraction=malicious_fraction,
        data_poisoning_enabled=data_enabled,
        poison_rate=poison_rate,
        poison_over_all_samples=poison_over_all_samples,
        trigger_type=norm_trigger_type,
        trigger_size=trigger_size,
        trigger_position=norm_pos,
        allowed_patch_sizes=clean_patch_sizes,
        noise_mean=noise_mean,
        noise_std=noise_std,
        noise_support=norm_support,
        randblend_reference_path=resolved_ref_str,
        randblend_reference_source=randblend_reference_source,
        randblend_reference_sha256=verified_sha,
        randblend_alpha=randblend_alpha,
        trigger_light_value=trigger_light_value,
        trigger_dark_value=trigger_dark_value,
        model_poisoning_enabled=model_enabled,
        scale_factor=scale_factor,
        clamp_running_var=clamp_running_var,
        scale_buffers=scale_buffers,
    )


def build_attack_config_from_yaml(
    raw_cfg: Mapping[str, Any],
    *,
    num_clients: int = 20,
    class_names: Sequence[str] = HAM10000_CLASSES,
    image_size: int = 224,
    mode_override: str | None = None,
    malicious_ids_override: Sequence[int] | None = None,
    poison_rate_override: float | None = None,
    scale_factor_override: float | None = None,
    seed_override: int | None = None,
    scale_buffers_override: bool | None = None,
    project_root: Path | None = None,
) -> AttackConfig:
    """Parse and strictly validate an AttackConfig from configs/attacks.yaml."""
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("Attack configuration must be a mapping.")

    for section in ("attacks", "data_poisoning", "model_poisoning"):
        if section not in raw_cfg or not isinstance(raw_cfg[section], Mapping):
            raise ValueError(f"Missing or invalid '{section}' section in attack config.")

    attacks_sec = raw_cfg["attacks"]
    data_sec = raw_cfg["data_poisoning"]
    model_sec = raw_cfg["model_poisoning"]

    raw_mode = mode_override if mode_override is not None else str(attacks_sec.get("mode", "clean"))
    mode = resolve_attack_mode(raw_mode)

    if mode_override is not None:
        enabled = mode != "clean"
        data_enabled = mode in {"data_only", "joint"}
        model_enabled = mode in {"model_only", "joint"}
    else:
        enabled = bool(attacks_sec.get("enabled", False))
        data_enabled = bool(data_sec.get("enabled", False)) if enabled else False
        model_enabled = bool(model_sec.get("enabled", False)) if enabled else False

        if not enabled and mode != "clean":
            raise ValueError(
                f"Inconsistent attack config: mode='{mode}' requires attacks.enabled=true."
            )
        if enabled and mode == "clean":
            raise ValueError(
                "Inconsistent attack config: attacks.enabled=true cannot use mode='clean'."
            )
        if enabled:
            expected_data = mode in {"data_only", "joint"}
            expected_model = mode in {"model_only", "joint"}
            if data_enabled != expected_data or model_enabled != expected_model:
                raise ValueError(
                    f"Inconsistent attack config for mode='{mode}': "
                    f"expected data_poisoning.enabled={expected_data} and "
                    f"model_poisoning.enabled={expected_model}."
                )

    seed = int(seed_override if seed_override is not None else attacks_sec.get("seed", 42))
    trigger_seed = int(attacks_sec.get("trigger_seed", seed))
    start_round = int(attacks_sec.get("start_round", 1))
    target_class = str(attacks_sec.get("target_class", "mel"))
    malicious_fraction = float(attacks_sec.get("malicious_client_fraction", 0.20))
    raw_ids = (
        malicious_ids_override
        if malicious_ids_override is not None
        else attacks_sec.get("malicious_client_ids")
    )

    poison_rate = float(
        poison_rate_override
        if poison_rate_override is not None
        else data_sec.get("poison_rate", 0.10)
    )
    raw_poison_all = data_sec.get("poison_over_all_samples", True)
    if not isinstance(raw_poison_all, bool):
        raise ValueError(
            f"data_poisoning.poison_over_all_samples must be boolean, got {raw_poison_all!r}."
        )

    trigger_type = str(data_sec.get("trigger_type", "checkerboard")).strip().lower()
    trigger_size = int(data_sec.get("trigger_size", 5))
    trigger_position = str(data_sec.get("trigger_position", "bottom-right")).strip().lower()

    scale_factor = float(
        scale_factor_override
        if scale_factor_override is not None
        else model_sec.get("scale_factor", 2.0)
    )
    clamp_running_var = bool(model_sec.get("clamp_running_var", True))
    scale_buffers = bool(
        scale_buffers_override
        if scale_buffers_override is not None
        else model_sec.get("scale_buffers", False)
    )

    return _validate_and_finalize_attack_config(
        enabled=enabled,
        mode=mode,
        seed=seed,
        trigger_seed=trigger_seed,
        start_round=start_round,
        target_class=target_class,
        class_names=class_names,
        num_clients=num_clients,
        image_size=image_size,
        raw_ids=raw_ids,
        malicious_fraction=malicious_fraction,
        data_enabled=data_enabled,
        poison_rate=poison_rate,
        poison_over_all_samples=raw_poison_all,
        trigger_type=trigger_type,
        trigger_size=trigger_size,
        trigger_position=trigger_position,
        allowed_patch_sizes=tuple(data_sec.get("allowed_sizes", DEFAULT_RANDOM_PATCH_SIZES)),
        noise_mean=float(data_sec.get("noise_mean", DEFAULT_GAUSSIAN_NOISE_MEAN)),
        noise_std=float(data_sec.get("noise_std", DEFAULT_GAUSSIAN_NOISE_STD)),
        noise_support=str(data_sec.get("noise_support", DEFAULT_GAUSSIAN_NOISE_SUPPORT)),
        randblend_reference_path=data_sec.get("reference_path"),
        randblend_reference_source=data_sec.get("reference_source"),
        randblend_reference_sha256=data_sec.get("reference_sha256"),
        randblend_alpha=float(data_sec.get("blend_alpha", DEFAULT_RANDBLEND_ALPHA)),
        trigger_light_value=int(data_sec.get("light_value", 255)),
        trigger_dark_value=int(data_sec.get("dark_value", 0)),
        model_enabled=model_enabled,
        scale_factor=scale_factor,
        clamp_running_var=clamp_running_var,
        scale_buffers=scale_buffers,
        project_root=project_root,
    )


def build_generalization_attack_config(
    raw_cfg: Mapping[str, Any],
    *,
    experiment: str,
    num_clients: int = 20,
    class_names: Sequence[str] = HAM10000_CLASSES,
    image_size: int = 224,
    malicious_ids_override: Sequence[int] | None = None,
    poison_rate_override: float | None = None,
    scale_factor_override: float | None = None,
    seed_override: int | None = None,
    trigger_seed_override: int | None = None,
    scale_buffers_override: bool | None = None,
    project_root: Path | None = None,
) -> tuple[str, AttackConfig]:
    """Parse configs/attack_generalization.yaml for C1..C3 and A1..A6."""
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("Attack generalization configuration must be a mapping.")

    for section in ("common", "triggers", "experiments"):
        if section not in raw_cfg or not isinstance(raw_cfg[section], Mapping):
            raise ValueError(
                f"Missing or invalid '{section}' section in attack_generalization.yaml."
            )

    exp_code = resolve_generalization_experiment(experiment)
    spec_fallback = GENERALIZATION_EXPERIMENT_SPECS[exp_code]

    experiments_sec = raw_cfg["experiments"]
    exp_entry = experiments_sec.get(exp_code)
    if not isinstance(exp_entry, Mapping):
        raise ValueError(
            f"Missing experiment definition '{exp_code}' in attack_generalization.yaml."
        )

    run_name = str(exp_entry.get("run_name", spec_fallback["run_name"])).strip()
    if not run_name:
        raise ValueError(f"Empty run_name for experiment '{exp_code}'.")

    trigger_family = str(exp_entry.get("trigger_family", spec_fallback["trigger_family"])).strip()
    mode = resolve_attack_mode(str(exp_entry.get("attack_mode", spec_fallback["attack_mode"])))
    if mode not in {"clean", "data_only", "joint"}:
        raise ValueError(
            f"Milestone 3A generalization experiment '{exp_code}' must use 'clean', "
            f"'data_only', or 'joint', got '{mode}'."
        )

    triggers_sec = raw_cfg["triggers"]
    trig_sec = triggers_sec.get(trigger_family)
    if not isinstance(trig_sec, Mapping):
        raise ValueError(f"Missing trigger definition '{trigger_family}' in 'triggers' section.")

    common = raw_cfg["common"]
    seed = int(seed_override if seed_override is not None else common.get("seed", 42))
    trigger_seed = int(
        trigger_seed_override
        if trigger_seed_override is not None
        else common.get("trigger_seed", seed)
    )
    start_round = int(common.get("start_round", 1))
    target_class = str(common.get("target_class", "mel"))
    is_clean_control = mode == "clean"
    if is_clean_control:
        if malicious_ids_override is not None and len(malicious_ids_override) > 0:
            raise ValueError(
                f"Clean control '{exp_code}' cannot accept non-empty malicious_ids_override."
            )
        if poison_rate_override is not None and poison_rate_override > 0.0:
            raise ValueError(
                f"Clean control '{exp_code}' cannot accept poison_rate_override > 0."
            )
        malicious_fraction = 0.0
        raw_ids: Sequence[int] | None = None
        poison_rate = 0.0
    else:
        malicious_fraction = float(common.get("malicious_client_fraction", 0.20))
        raw_ids = (
            malicious_ids_override
            if malicious_ids_override is not None
            else common.get("malicious_client_ids")
        )
        poison_rate = float(
            poison_rate_override
            if poison_rate_override is not None
            else common.get("poison_rate", 0.10)
        )
    raw_poison_all = common.get("poison_over_all_samples", True)
    if not isinstance(raw_poison_all, bool):
        raise ValueError(
            f"common.poison_over_all_samples must be boolean, got {raw_poison_all!r}."
        )

    scale_factor = float(
        scale_factor_override
        if scale_factor_override is not None
        else common.get("scale_factor", 2.0)
    )
    scale_buffers = bool(
        scale_buffers_override
        if scale_buffers_override is not None
        else common.get("scale_buffers", False)
    )
    clamp_running_var = bool(common.get("clamp_running_var", True))

    trigger_type = str(trig_sec.get("trigger_type", trigger_family)).strip().lower()
    allowed_sizes = trig_sec.get("allowed_sizes", list(DEFAULT_RANDOM_PATCH_SIZES))
    position_mode = str(
        trig_sec.get(
            "position_mode",
            "random_uniform" if trigger_type == "random_patch" else "bottom-right",
        )
    )

    cfg = _validate_and_finalize_attack_config(
        enabled=not is_clean_control,
        mode=mode,
        seed=seed,
        trigger_seed=trigger_seed,
        start_round=start_round,
        target_class=target_class,
        class_names=class_names,
        num_clients=num_clients,
        image_size=image_size,
        raw_ids=raw_ids,
        malicious_fraction=malicious_fraction,
        data_enabled=mode in {"data_only", "joint"},
        poison_rate=poison_rate,
        poison_over_all_samples=raw_poison_all,
        trigger_type=trigger_type,
        trigger_size=int(trig_sec.get("trigger_size", 5)),
        trigger_position=position_mode,
        allowed_patch_sizes=allowed_sizes,
        noise_mean=float(trig_sec.get("mean", DEFAULT_GAUSSIAN_NOISE_MEAN)),
        noise_std=float(trig_sec.get("std", DEFAULT_GAUSSIAN_NOISE_STD)),
        noise_support=str(trig_sec.get("spatial_support", DEFAULT_GAUSSIAN_NOISE_SUPPORT)),
        randblend_reference_path=trig_sec.get("reference_path"),
        randblend_reference_source=(
            str(trig_sec["reference_source"]) if trig_sec.get("reference_source") else None
        ),
        randblend_reference_sha256=(
            str(trig_sec["reference_sha256"]) if trig_sec.get("reference_sha256") else None
        ),
        randblend_alpha=float(trig_sec.get("blend_alpha", DEFAULT_RANDBLEND_ALPHA)),
        trigger_light_value=int(trig_sec.get("light_value", 255)),
        trigger_dark_value=int(trig_sec.get("dark_value", 0)),
        model_enabled=(mode == "joint"),
        scale_factor=scale_factor,
        clamp_running_var=clamp_running_var,
        scale_buffers=scale_buffers,
        project_root=project_root,
    )
    return run_name, cfg
