"""Model backbones and parameter serialization utilities (Milestone 2)."""

from hatfl.models.model_utils import (
    array_record_to_model,
    build_optimizer,
    get_float_state_keys,
    get_parameters,
    model_to_array_record,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    predict_and_evaluate,
    set_parameters,
    train_local_epochs,
)
from hatfl.models.resnet import create_resnet18, create_resnet18_mnist, select_device

__all__ = [
    "array_record_to_model",
    "build_optimizer",
    "create_resnet18",
    "create_resnet18_mnist",
    "get_float_state_keys",
    "get_parameters",
    "model_to_array_record",
    "ndarrays_to_parameters",
    "parameters_to_ndarrays",
    "predict_and_evaluate",
    "select_device",
    "set_parameters",
    "train_local_epochs",
]
