"""Joint data poisoning and model poisoning backdoor attack modules (Milestone 3)."""

from hatfl.attacks.attack_config import (
    EXPERIMENT_MODE_ALIASES,
    EXPERIMENT_RUN_NAMES,
    SUPPORTED_ATTACK_MODES,
    AttackConfig,
    build_attack_config_from_yaml,
    resolve_attack_mode,
    select_malicious_clients,
)
from hatfl.attacks.data_poisoning import (
    PoisonedHAM10000Dataset,
    build_pil_stage_transform,
    build_tensor_normalize_transform,
    select_poison_indices,
)
from hatfl.attacks.evaluation import (
    compute_attack_success_rate,
    create_triggered_validation_dataloader,
    evaluate_triggered_asr,
)
from hatfl.attacks.model_poisoning import apply_model_poisoning_to_model, scale_model_update
from hatfl.attacks.triggers import (
    SUPPORTED_TRIGGER_POSITIONS,
    SUPPORTED_TRIGGER_TYPES,
    apply_trigger_to_pil,
    compute_trigger_coordinates,
    generate_checkerboard_patch,
)

__all__ = [
    "AttackConfig",
    "EXPERIMENT_MODE_ALIASES",
    "EXPERIMENT_RUN_NAMES",
    "PoisonedHAM10000Dataset",
    "SUPPORTED_ATTACK_MODES",
    "SUPPORTED_TRIGGER_POSITIONS",
    "SUPPORTED_TRIGGER_TYPES",
    "apply_model_poisoning_to_model",
    "apply_trigger_to_pil",
    "build_attack_config_from_yaml",
    "build_pil_stage_transform",
    "build_tensor_normalize_transform",
    "compute_attack_success_rate",
    "compute_trigger_coordinates",
    "create_triggered_validation_dataloader",
    "evaluate_triggered_asr",
    "generate_checkerboard_patch",
    "resolve_attack_mode",
    "scale_model_update",
    "select_malicious_clients",
    "select_poison_indices",
]
