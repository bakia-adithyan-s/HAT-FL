"""CLI runner for MNIST Flower FedAvg clean baseline (smoke and full modes)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.federated.mnist_simulation import run_mnist_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HAT-FL MNIST Flower FedAvg baseline.")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_mnist_baseline(
        mode=args.mode,
        num_clients=args.clients,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        device_override=args.device,
        run_name=args.run_name,
    )
    print(f"\n========== MNIST BASELINE RUN: {summary.run_name} ==========")
    print(
        f"Clients/Rounds: {summary.num_clients}c / {summary.num_rounds}r | "
        f"Epochs: {summary.local_epochs} | Duration: {summary.duration_sec:.2f}s | "
        f"Failures: {summary.client_failures}"
    )
    print(
        f"Best Val: round={summary.best_round}, acc={summary.best_accuracy:.4f}, "
        f"macro_f1={summary.best_macro_f1:.4f}, weighted_f1={summary.best_weighted_f1:.4f}"
    )
    print(f"Experiments: {summary.experiment_dir}\nCheckpoints: {summary.checkpoint_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
