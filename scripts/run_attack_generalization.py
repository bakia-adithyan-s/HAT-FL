"""CLI runner for HAT-FL Milestone 3A controlled attack generalization experiments (A1..A6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.federated import BaselineRunSummary, run_attack_generalization_experiment  # noqa: E402

EXPERIMENT_CHOICES = (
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
    "all_data_with_controls",
    "all_joint",
    "all",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 3A TSF-inspired attack generalization experiments (A1..A6).",
    )
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENT_CHOICES,
        default="A1",
        help=(
            "A1..A3 (data-only: random_patch, gaussian_noise, randblend), "
            "A4..A6 (joint), all_data, all_joint, or all."
        ),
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
    parser.add_argument("--seed", type=int, default=None, help="Override FL/model seed.")
    parser.add_argument("--attack-seed", type=int, default=None, help="Override attack seed.")
    parser.add_argument("--trigger-seed", type=int, default=None, help="Override trigger seed.")
    parser.add_argument("--poison-rate", type=float, default=None, help="Override poison rate.")
    parser.add_argument(
        "--scale-factor", type=float, default=None, help="Override model update scale factor."
    )
    parser.add_argument(
        "--scale-buffers",
        action="store_true",
        help="Explicitly scale BatchNorm running buffers (default: False).",
    )
    parser.add_argument(
        "--malicious-ids",
        type=int,
        nargs="+",
        default=None,
        help="Explicit malicious client IDs (in smoke mode defaults to [0]).",
    )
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
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Explicit output run name (single experiment only).",
    )
    return parser.parse_args()


def _resolve_experiment_list(choice: str) -> list[str]:
    if choice == "all_clean":
        return ["C1", "C2", "C3"]
    if choice == "all_data":
        return ["A1", "A2", "A3"]
    if choice == "all_data_with_controls":
        return ["C1", "C2", "C3", "A1", "A2", "A3"]
    if choice == "all_joint":
        return ["A4", "A5", "A6"]
    if choice == "all":
        return ["C1", "C2", "C3", "A1", "A2", "A3", "A4", "A5", "A6"]
    return [choice]


def _print_summary(summary: BaselineRunSummary, exp_code: str) -> None:
    print(f"\n========== HAT-FL GENERALIZATION RUN ({exp_code}): {summary.run_name} ==========")
    print(
        f"Attack Mode   : {summary.attack_mode} | Clients/Rounds: "
        f"{summary.num_clients}c / {summary.num_rounds}r"
    )
    print(f"Duration      : {summary.duration_sec:.2f}s | Seed: {summary.seed}")
    print(
        f"Best Clean Val: round={summary.best_round}, acc={summary.best_accuracy:.4f}, "
        f"macro_f1={summary.best_macro_f1:.4f}, weighted_f1={summary.best_weighted_f1:.4f}"
    )
    if summary.final_asr is not None:
        print(
            f"Attack ASR    : final={summary.final_asr:.4f}, "
            f"at_best_round={summary.asr_at_best_round:.4f}, max={summary.max_asr:.4f}"
        )
    print(f"Experiments   : {summary.experiment_dir}")
    print(f"Checkpoints   : {summary.checkpoint_dir}")
    print("\nPer-round clean validation & ASR metrics:")
    for row in summary.rounds_history:
        asr_str = (
            f"asr={row['asr']:.4f} ({row['asr_target_hits']}/{row['asr_eligible_samples']})"
            if "asr" in row
            else "asr=n/a"
        )
        print(
            f"  Round {row['round']:2d} | loss={row['loss']:.4f} | "
            f"acc={row['accuracy']:.4f} | macro_f1={row['macro_f1']:.4f} | "
            f"weighted_f1={row['weighted_f1']:.4f} | {asr_str}"
        )


def main() -> int:
    args = parse_args()
    experiments = _resolve_experiment_list(args.experiment)
    if len(experiments) > 1 and args.run_name is not None:
        raise ValueError("--run-name cannot be combined with multi-experiment presets.")

    summaries: list[tuple[str, BaselineRunSummary]] = []
    for exp_code in experiments:
        exp_malicious_ids = args.malicious_ids
        if (
            exp_malicious_ids is None
            and exp_code not in {"C1", "C2", "C3"}
            and args.mode == "smoke"
            and args.clients is None
        ):
            exp_malicious_ids = [0]

        summary = run_attack_generalization_experiment(
            experiment=exp_code,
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
            malicious_client_ids=exp_malicious_ids,
            poison_rate=args.poison_rate,
            scale_factor=args.scale_factor,
            scale_buffers=True if args.scale_buffers else None,
            attack_seed=args.attack_seed,
            trigger_seed=args.trigger_seed,
            run_name=args.run_name,
        )
        _print_summary(summary, exp_code)
        summaries.append((exp_code, summary))

    if len(summaries) > 1:
        print("\n========== GENERALIZATION EXPERIMENT SUMMARY ==========")
        for code, s in summaries:
            final_row = s.rounds_history[-1]
            print(
                f"{code} | {s.run_name:28s} | mode={s.attack_mode:9s} | "
                f"final_acc={final_row['accuracy']:.4f} | final_asr={s.final_asr:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
