"""Flower ServerApp entrypoint executing FedAvg and global validation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Result


def create_server_app(
    initial_arrays: ArrayRecord,
    strategy: FedAvg,
    num_rounds: int,
    train_config: ConfigRecord,
    evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
    result_collector: dict[str, Any] | None = None,
) -> ServerApp:
    """Create a Flower ServerApp running FedAvg for `num_rounds` rounds."""
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        result: Result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=num_rounds,
            train_config=train_config,
            evaluate_fn=evaluate_fn,
        )
        if result_collector is not None:
            result_collector["result"] = result

    return app
