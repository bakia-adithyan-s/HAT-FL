"""CLI runner for the HAT-FL Flower FedAvg baseline (smoke and full 20-client modes)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.federated import run_federated_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HAT-FL Flower FedAvg baseline simulation on HAM10000.",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="smoke (3 clients, 2 rounds default) or full (20 clients, 5 rounds default).",
    )
    parser.add_argument("--clients", type=int, default=None, help="Override number of clients.")
    parser.add_argument("--rounds", type=int, default=None, help="Override federated rounds.")
    parser.add_argument("--local-epochs", type=int, default=None, help="Override local epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights for ResNet18.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override compute device ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--client-num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers inside Ray client actors (default 0).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Explicit output run name.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_federated_baseline(
        mode=args.mode,
        num_clients=args.clients,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        pretrained=False if args.no_pretrained else None,
        client_num_workers=args.client_num_workers,
        device_override=args.device,
        run_name=args.run_name,
    )

    print("\n========== HAT-FL BASELINE RUN SUMMARY ==========")
    print(f"Run name      : {summary.run_name}")
    print(f"Clients/Rounds: {summary.num_clients} clients, {summary.num_rounds} rounds")
    print(f"Local epochs  : {summary.local_epochs} | Batch size: {summary.batch_size}")
    print(f"Learning rate : {summary.learning_rate} | Seed: {summary.seed}")
    print(f"Duration      : {summary.duration_sec:.2f}s")
    print(
        f"Best Val      : round={summary.best_round}, "
        f"acc={summary.best_accuracy:.4f}, macro_f1={summary.best_macro_f1:.4f}"
    )
    print(f"Experiments   : {summary.experiment_dir}")
    print(f"Checkpoints   : {summary.checkpoint_dir}")
    print("\nPer-round global validation metrics:")
    for row in summary.rounds_history:
        print(
            f"  Round {row['round']:2d} | loss={row['loss']:.4f} | "
            f"acc={row['accuracy']:.4f} | macro_p={row['macro_precision']:.4f} | "
            f"macro_r={row['macro_recall']:.4f} | macro_f1={row['macro_f1']:.4f} | "
            f"weighted_f1={row['weighted_f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
