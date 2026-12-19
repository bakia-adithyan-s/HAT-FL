"""CLI runner for the redesigned 18-condition MNIST Milestone 3 six-attack suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.attacks.six_attacks import ALL_M3_CONDITIONS  # noqa: E402
from hatfl.federated.m3_six_attack_runner import run_m3_six_attack_condition  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run redesigned MNIST M3 six-attack suite (C1..C6, A1..A6, J1..J6)."
    )
    parser.add_argument(
        "--condition",
        choices=(*ALL_M3_CONDITIONS, "all_clean", "all_data", "all_joint", "all"),
        default="C1",
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--malicious-ids", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-prefix", type=str, default=None)
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def _resolve(choice: str) -> list[str]:
    if choice == "all_clean":
        return [f"C{i}" for i in range(1, 7)]
    if choice == "all_data":
        return [f"A{i}" for i in range(1, 7)]
    if choice == "all_joint":
        return [f"J{i}" for i in range(1, 7)]
    if choice == "all":
        return list(ALL_M3_CONDITIONS)
    return [choice]


def main() -> int:
    args = parse_args()
    conds = _resolve(args.condition)
    for cid in conds:
        r_override = f"{args.run_prefix}_{cid}" if args.run_prefix else None
        summary = run_m3_six_attack_condition(
            cid,
            mode=args.mode,
            num_clients_override=args.clients,
            num_rounds_override=args.rounds,
            malicious_ids_override=args.malicious_ids,
            run_name_override=r_override,
            device_override=args.device,
            allow_overwrite=args.allow_overwrite,
        )
        print(
            f"[{summary.condition_id}:{summary.run_name}] {summary.trigger_family} | "
            f"{summary.mode} | {summary.duration_sec:.2f}s | fail={summary.client_failures} | "
            f"p/f={summary.total_poisoned}/{summary.total_label_flipped} | "
            f"acc={summary.final_accuracy*100:.2f}% mf1={summary.final_macro_f1*100:.2f}% "
            f"wf1={summary.final_weighted_f1*100:.2f}% | "
            f"asr={summary.final_asr*100:.2f}% "
            f"({summary.final_asr_hits}/{summary.final_asr_eligible})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
