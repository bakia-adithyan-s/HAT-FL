"""Attack configuration validation and deterministic malicious client selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hatfl.attacks.triggers import SUPPORTED_TRIGGER_POSITIONS, SUPPORTED_TRIGGER_TYPES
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


def resolve_attack_mode(mode: str) -> str:
    """Normalize an attack mode or experiment alias (E0..E3) into canonical mode name."""
    key = mode.strip().upper()
    if key in EXPERIMENT_MODE_ALIASES:
        return EXPERIMENT_MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported attack mode '{mode}'. Expected one of {SUPPORTED_ATTACK_MODES} or E0..E3."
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
    if not 0.0 <= malicious_client_fraction <= 1.0:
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

    def is_client_malicious(self, client_id: int, server_round: int = 1) -> bool:
        """Return True if client_id executes an active attack at server_round."""
        return (
            self.enabled
            and server_round >= self.start_round
            and client_id in self.malicious_client_ids
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize attack configuration into a JSON-friendly dictionary."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "seed": self.seed,
            "start_round": self.start_round,
            "target_class": self.target_class,
            "target_label_idx": self.target_label_idx,
            "malicious_client_ids": list(self.malicious_client_ids),
            "malicious_client_fraction": self.malicious_client_fraction,
            "data_poisoning_enabled": self.data_poisoning_enabled,
            "poison_rate": self.poison_rate,
            "trigger_type": self.trigger_type,
            "trigger_size": self.trigger_size,
            "trigger_position": self.trigger_position,
            "model_poisoning_enabled": self.model_poisoning_enabled,
            "scale_factor": self.scale_factor,
            "clamp_running_var": self.clamp_running_var,
            "scale_buffers": self.scale_buffers,
        }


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
    start_round = int(attacks_sec.get("start_round", 1))
    if start_round < 1:
        raise ValueError(f"attacks.start_round must be >= 1, got {start_round}.")

    target_class = str(attacks_sec.get("target_class", "mel"))
    if target_class not in class_names:
        raise ValueError(
            f"Invalid target_class '{target_class}'. Must be one of {tuple(class_names)}."
        )
    target_label_idx = list(class_names).index(target_class)

    malicious_fraction = float(attacks_sec.get("malicious_client_fraction", 0.20))
    raw_ids = (
        malicious_ids_override
        if malicious_ids_override is not None
        else attacks_sec.get("malicious_client_ids")
    )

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
        # Validate basic integer/non-negative/uniqueness invariants when attacks are disabled.
        if raw_ids is not None and len(raw_ids) > 0:
            for raw_cid in raw_ids:
                if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid < 0:
                    raise ValueError(f"Invalid malicious client ID in config: {raw_cid!r}.")
            if len(set(raw_ids)) != len(raw_ids):
                raise ValueError(f"Duplicate malicious client IDs in config: {list(raw_ids)}.")
        selected_ids = ()

    poison_rate = float(
        poison_rate_override
        if poison_rate_override is not None
        else data_sec.get("poison_rate", 0.10)
    )
    if not math.isfinite(poison_rate) or not 0.0 <= poison_rate <= 1.0:
        raise ValueError(f"data_poisoning.poison_rate must be in [0.0, 1.0], got {poison_rate}.")
    if data_enabled and poison_rate == 0.0:
        raise ValueError("data_poisoning.poison_rate must be > 0.0 when data poisoning is enabled.")

    trigger_type = str(data_sec.get("trigger_type", "checkerboard")).strip().lower()
    if trigger_type not in SUPPORTED_TRIGGER_TYPES:
        raise ValueError(
            f"Unsupported trigger_type '{trigger_type}'. "
            f"Expected one of {SUPPORTED_TRIGGER_TYPES}."
        )

    trigger_size = int(data_sec.get("trigger_size", 5))
    if not 1 <= trigger_size <= image_size:
        raise ValueError(
            f"data_poisoning.trigger_size must be in [1, {image_size}], got {trigger_size}."
        )

    trigger_position = str(data_sec.get("trigger_position", "bottom-right")).strip().lower()
    if trigger_position not in SUPPORTED_TRIGGER_POSITIONS:
        raise ValueError(
            f"Unsupported trigger_position '{trigger_position}'. "
            f"Expected one of {SUPPORTED_TRIGGER_POSITIONS}."
        )

    scale_factor = float(
        scale_factor_override
        if scale_factor_override is not None
        else model_sec.get("scale_factor", 5.0)
    )
    if not math.isfinite(scale_factor) or scale_factor < 0.0:
        raise ValueError(
            f"model_poisoning.scale_factor must be finite and >= 0.0, got {scale_factor}."
        )

    clamp_running_var = bool(model_sec.get("clamp_running_var", True))
    scale_buffers = bool(
        scale_buffers_override
        if scale_buffers_override is not None
        else model_sec.get("scale_buffers", False)
    )

    return AttackConfig(
        enabled=enabled,
        mode=mode,
        seed=seed,
        start_round=start_round,
        target_class=target_class,
        target_label_idx=target_label_idx,
        malicious_client_ids=selected_ids,
        malicious_client_fraction=malicious_fraction,
        data_poisoning_enabled=data_enabled,
        poison_rate=poison_rate,
        trigger_type=trigger_type,
        trigger_size=trigger_size,
        trigger_position=trigger_position,
        model_poisoning_enabled=model_enabled,
        scale_factor=scale_factor,
        clamp_running_var=clamp_running_var,
        scale_buffers=scale_buffers,
    )
