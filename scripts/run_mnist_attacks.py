"""CLI runner for MNIST Milestone 3 controlled backdoor attacks (E0..E3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.federated.mnist_simulation import MNISTRunSummary, run_mnist_attack_experiment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MNIST M3 attack experiments (E0..E3).")
    parser.add_argument(
        "--experiment",
        choices=("E0", "E1", "E2", "E3", "all"),
        default="E0",
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--attack-seed", type=int, default=None)
    parser.add_argument("--poison-rate", type=float, default=None)
    parser.add_argument("--scale-factor", type=float, default=None)
    parser.add_argument("--malicious-ids", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def _print(summary: MNISTRunSummary) -> None:
    asr_s = f" | final_asr={summary.final_asr:.4f}" if summary.final_asr is not None else ""
    print(
        f"[{summary.run_name}] mode={summary.attack_mode} | "
        f"{summary.num_clients}c/{summary.num_rounds}r | "
        f"{summary.duration_sec:.2f}s | failures={summary.client_failures} | "
        f"best_r={summary.best_round} acc={summary.best_accuracy:.4f} "
        f"mf1={summary.best_macro_f1:.4f} wf1={summary.best_weighted_f1:.4f}{asr_s}"
    )


def main() -> int:
    args = parse_args()
    if args.experiment == "all" and args.run_name is not None:
        raise ValueError("--run-name cannot be combined with --experiment all.")
    exps = ["E0", "E1", "E2", "E3"] if args.experiment == "all" else [args.experiment]
    for exp in exps:
        mal_ids = args.malicious_ids
        if mal_ids is None and args.mode == "smoke":
            mal_ids = [0]
        summary = run_mnist_attack_experiment(
            experiment=exp,
            mode=args.mode,
            num_clients=args.clients,
            num_rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            attack_seed=args.attack_seed,
            poison_rate=args.poison_rate,
            scale_factor=args.scale_factor,
            malicious_client_ids=mal_ids,
            device_override=args.device,
            run_name=args.run_name,
        )
        _print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
