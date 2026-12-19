"""Validate active HAT-FL MNIST configuration and prepared client partition without running FL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.attacks.six_attacks import ALL_M3_CONDITIONS, resolve_m3_condition  # noqa: E402
from hatfl.utils.experiment_config import (  # noqa: E402
    ConfigConsistencyError,
    resolve_effective_federated_config,
    resolve_effective_m3_six_attacks_config,
    validate_prepared_mnist_partition,
)
from hatfl.utils.paths import get_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate MNIST configuration consistency and on-disk partition compatibility."
    )
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--clients", type=int, default=None, help="Optional client-count override.")
    parser.add_argument(
        "--skip-partition-check",
        action="store_true",
        help="Validate YAML consistency only without checking prepared on-disk manifests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = get_paths()
    try:
        eff_fed = resolve_effective_federated_config(
            paths=paths,
            num_clients_override=args.clients,
        )
        ds_cfg = eff_fed["dataset"]
        part_cfg = ds_cfg["partitioning"]
        sim_cfg = eff_fed["federated"]["simulation"]
        m3_cfg = resolve_effective_m3_six_attacks_config(paths=paths)

        eff_clients = (
            int(args.clients)
            if args.clients is not None
            else (
                int(sim_cfg["smoke_test_clients"])
                if args.mode == "smoke"
                else int(part_cfg["num_clients"])
            )
        )
        eff_rounds = (
            int(sim_cfg["num_rounds"]) if args.mode == "smoke" else int(sim_cfg["full_rounds"])
        )

        print(f"[PASS] Authoritative dataset config : {paths.configs_dir / 'mnist_dataset.yaml'}")
        print(f"[PASS] Data root                    : {paths.mnist_root}")
        print(
            f"[PASS] Dataset geometry             : {ds_cfg['dataset']['name']} | "
            f"{ds_cfg['dataset']['channels']}ch {ds_cfg['dataset']['image_size']}x"
            f"{ds_cfg['dataset']['image_size']} | {ds_cfg['dataset']['num_classes']} classes"
        )
        print(
            f"[PASS] Authoritative num_clients    : {part_cfg['num_clients']} "
            f"(alpha={part_cfg['dirichlet_alpha']}, seed={part_cfg['seed']}, "
            f"min_samples={part_cfg['min_samples_per_client']})"
        )
        print(
            f"[PASS] Mode '{args.mode}' effective run     : "
            f"{eff_clients}c / {eff_rounds}r | "
            f"malicious={m3_cfg['common']['malicious_client_ids']}"
        )

        # Validate all 18 M3 conditions resolve cleanly against the authoritative config
        eff_mal = [0] if args.mode == "smoke" else None
        for cid in ALL_M3_CONDITIONS:
            resolve_m3_condition(
                m3_cfg,
                cid,
                num_clients_override=eff_clients,
                num_rounds_override=eff_rounds,
                malicious_ids_override=eff_mal,
                project_root=paths.project_root,
            )
        print(f"[PASS] All {len(ALL_M3_CONDITIONS)} M3 six-attack conditions resolved cleanly.")

        if args.mode == "full" and not args.skip_partition_check:
            rep = validate_prepared_mnist_partition(
                expected_num_clients=eff_clients,
                expected_alpha=float(part_cfg["dirichlet_alpha"]),
                expected_seed=int(part_cfg["seed"]),
                expected_min_samples=int(part_cfg["min_samples_per_client"]),
                paths=paths,
                expected_class_names=tuple(str(c) for c in ds_cfg["dataset"]["class_names"]),
            )
            print(
                f"[PASS] Prepared MNIST partition     : {rep.num_clients} clients | "
                f"{rep.total_samples} samples | dup={rep.duplicate_samples} | "
                f"alpha={rep.alpha} | seed={rep.seed}"
            )
        elif args.mode == "smoke":
            print(
                "[INFO] Smoke mode intentionally uses smoke_test_clients; partition check skipped."
            )
        else:
            print("[INFO] Partition check skipped by --skip-partition-check.")

        print("\nCONFIG_VALIDATION_PASSED")
        return 0
    except (ConfigConsistencyError, ValueError, FileNotFoundError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
