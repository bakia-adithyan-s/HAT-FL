"""Flower federated client/server apps, strategies, and simulation runner (Milestone 2)."""

from hatfl.federated.client_app import build_compact_client_records, create_client_app
from hatfl.federated.server_app import create_server_app
from hatfl.federated.simulation import BaselineRunSummary, run_federated_baseline
from hatfl.federated.strategy import create_fedavg_strategy, make_server_evaluate_fn

__all__ = [
    "BaselineRunSummary",
    "build_compact_client_records",
    "create_client_app",
    "create_fedavg_strategy",
    "create_server_app",
    "make_server_evaluate_fn",
    "run_federated_baseline",
]
