"""CLI runner for MNIST Milestone 3A attack generalization (C1..C3, A1..A6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.federated.mnist_simulation import (  # noqa: E402
    MNISTRunSummary,
    run_mnist_generalization_experiment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MNIST M3A TSF-inspired trigger generalization experiments."
    )
    parser.add_argument(
        "--experiment",
        choices=(
            "C1",
            "C2",
            "C3",
            "A1",
            "A2",
            "A3",
            "A4",
            "A5",
            "A6",
            "all_clean",
            "all_data",
            "all_joint",
            "all",
        ),
        default="A1",
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--attack-seed", type=int, default=None)
    parser.add_argument("--trigger-seed", type=int, default=None)
    parser.add_argument("--poison-rate", type=float, default=None)
    parser.add_argument("--scale-factor", type=float, default=None)
    parser.add_argument("--malicious-ids", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def _resolve(choice: str) -> list[str]:
    if choice == "all_clean":
        return ["C1", "C2", "C3"]
    if choice == "all_data":
        return ["A1", "A2", "A3"]
    if choice == "all_joint":
        return ["A4", "A5", "A6"]
    if choice == "all":
        return ["C1", "C2", "C3", "A1", "A2", "A3", "A4", "A5", "A6"]
    return [choice]


def _print(summary: MNISTRunSummary, exp: str) -> None:
    asr_s = f" | final_asr={summary.final_asr:.4f}" if summary.final_asr is not None else ""
    print(
        f"[{exp}:{summary.run_name}] mode={summary.attack_mode} | "
        f"{summary.num_clients}c/{summary.num_rounds}r | "
        f"{summary.duration_sec:.2f}s | failures={summary.client_failures} | "
        f"best_r={summary.best_round} acc={summary.best_accuracy:.4f} "
        f"mf1={summary.best_macro_f1:.4f} wf1={summary.best_weighted_f1:.4f}{asr_s}"
    )


def main() -> int:
    args = parse_args()
    exps = _resolve(args.experiment)
    if len(exps) > 1 and args.run_name is not None:
        raise ValueError("--run-name cannot be combined with multi-experiment selections.")
    for exp in exps:
        mal_ids = args.malicious_ids
        if mal_ids is None and args.mode == "smoke" and exp.startswith("A"):
            mal_ids = [0]
        summary = run_mnist_generalization_experiment(
            experiment=exp,
            mode=args.mode,
            num_clients=args.clients,
            num_rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            attack_seed=args.attack_seed,
            trigger_seed=args.trigger_seed,
            poison_rate=args.poison_rate,
            scale_factor=args.scale_factor,
            malicious_client_ids=mal_ids,
            device_override=args.device,
            run_name=args.run_name,
        )
        _print(summary, exp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
