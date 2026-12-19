"""Flower federated server app, FedAvg strategy, and active MNIST simulation runners."""

from hatfl.federated.mnist_simulation import (
    MNIST_PROTECTED_RUN_NAMES,
    MNISTRunSummary,
    run_mnist_attack_experiment,
    run_mnist_baseline,
    run_mnist_generalization_experiment,
)
from hatfl.federated.server_app import create_server_app
from hatfl.federated.strategy import create_fedavg_strategy, make_server_evaluate_fn

__all__ = [
    "MNISTRunSummary",
    "MNIST_PROTECTED_RUN_NAMES",
    "create_fedavg_strategy",
    "create_server_app",
    "make_server_evaluate_fn",
    "run_mnist_attack_experiment",
    "run_mnist_baseline",
    "run_mnist_generalization_experiment",
]
