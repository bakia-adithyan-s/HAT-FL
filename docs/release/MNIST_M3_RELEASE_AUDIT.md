# HAT-FL — MNIST & Milestone 3 Six-Attack Release Audit

> **Branch:** `feature/m3-six-attack-redesign` → merge target `main`  
> **Base Commit:** `3077533df86baffaa76fdea14f017e28359f6bd2` (`v0.4a-attack-generalization`)  
> **Target Release Tag:** `v0.3-mnist-attacks` (annotated, pointing to verified `main` merge commit)  
> **Scope Boundary:** **No** immutable deliverable branch created. **No** Milestone 4 implementation started. **No** full FL experiments rerun.  
> **Audit Date:** 2026-12-19

---

## 1. Configuration Dependency Table (After Fix)

| Parameter | Authoritative Source | Dependent Consumers | Notes |
|---|---|---|---|
| `num_clients` (`20`) | `configs/mnist_dataset.yaml` (`partitioning.num_clients`) | `prepare_mnist.py`, `inspect_mnist.py`, `mnist_simulation.py`, `m3_six_attack_runner.py`, `validate_experiment_config.py` | Removed duplicate keys from `mnist_federated.yaml` & `mnist_m3_six_attacks.yaml` |
| `dirichlet_alpha` (`0.5`) | `configs/mnist_dataset.yaml` (`partitioning.dirichlet_alpha`) | Same as above | Cross-checked against on-disk `partition_summary.json` |
| `partition_seed` (`42`) | `configs/mnist_dataset.yaml` (`partitioning.seed`) | Same as above | Cross-checked against on-disk `partition_summary.json` |
| `min_samples_per_client` (`10`) | `configs/mnist_dataset.yaml` (`partitioning.min_samples_per_client`) | Same as above | Replaced hardcoded `10` in `m3_six_attack_runner.py` |
| `image_size`, `channels`, `num_classes`, `class_names` | `configs/mnist_dataset.yaml` (`dataset.*`) | `mnist_model.yaml` (cross-checked), `mnist_m3_six_attacks.yaml` (inherited) | `validate_model_against_dataset()` aborts on mismatch |
| `optimizer`, `learning_rate`, `weight_decay`, `batch_size`, `local_epochs` | `configs/mnist_model.yaml` (`training.*`) | `mnist_simulation.py`, `m3_six_attack_runner.py` | Removed duplicates from `mnist_m3_six_attacks.yaml` |
| `smoke_test_clients` (`3`), smoke `num_rounds` (`2`), `full_rounds` (`5`), `fl_seed` (`42`) | `configs/mnist_federated.yaml` (`simulation.*`, `strategy.seed`) | `mnist_simulation.py`, `m3_six_attack_runner.py`, `validate_experiment_config.py` | Intentional smoke override; does not affect full config |
| `target_class` (`"0"`), `malicious_client_ids` (`[0,1,2,3]`), `poison_rate` (`0.10`), `model_update_scale` (`2.0`), `scale_buffers` (`false`), 6 triggers, 18 conditions | `configs/mnist_m3_six_attacks.yaml` | `six_attacks.py`, `m3_six_attack_runner.py`, `generate_m3_visual_and_scaling_evidence.py`, `validate_experiment_config.py` | Validated strictly for bounds, uniqueness, and target membership |

---

## 2. Before / After Inconsistencies Found & Fixed

1. **Duplicated `num_clients: 20` in 3 YAML files** (`mnist_dataset.yaml`, `mnist_federated.yaml`, `mnist_m3_six_attacks.yaml`): Fixed by removing duplicates from `mnist_federated.yaml` and `mnist_m3_six_attacks.yaml` and inheriting strictly via `src/hatfl/utils/experiment_config.py`. Conflicting explicit values now raise `ConfigConsistencyError`.
2. **Duplicated dataset geometry, training hyperparameters, FL rounds, and seeds in `mnist_m3_six_attacks.yaml`**: Removed duplicates and unified inheritance from `mnist_dataset.yaml`, `mnist_model.yaml`, and `mnist_federated.yaml`.
3. **Missing on-disk partition validation before Ray/Flower startup**: Implemented `validate_prepared_mnist_partition()` called by `m3_six_attack_runner.py`, `mnist_simulation.py` (full mode), and `scripts/validate_experiment_config.py`. Checks client count, contiguous `client_00.csv..client_{N-1:02d}.csv`, zero cross-client leakage, exact `train.csv` coverage, `alpha`, `seed`, and `min_samples_per_client`.
4. **Hardcoded `range(4)` and `"20-client"` log in `scripts/inspect_mnist.py`**: Updated to read `num_clients` and `malicious_client_ids` from config.
5. **Hardcoded `min_samples_per_client=10` in `m3_six_attack_runner.py`**: Now read from `mnist_dataset.yaml`.
6. **Stale orphaned client CSVs when reducing `num_clients` with `--write --force`**: Detected 10 leftover files (`client_20.csv`–`client_29.csv` from `21:08:06` prior to the `21:10:24` 20-client regeneration) in `D:\bakia\datasets\MNIST\clients\`. Safely quarantined to `D:\bakia\datasets\MNIST\clients_stale_30c_backup\` (zero data deleted) and fixed `save_mnist_client_partitions(..., overwrite=True)` in `src/hatfl/data/mnist.py` to prune stale higher-numbered `client_*.csv` files automatically.
7. **Silent fallback defaults in `resolve_m3_condition()`**: Replaced silent `common.get("num_clients", 20)` / `num_rounds` defaults with explicit errors when not resolved through `resolve_effective_m3_six_attacks_config()`.
8. **Missing standalone config validator CLI**: Added `scripts/validate_experiment_config.py` supporting `--mode full|smoke`, `--clients <N>`, and `--skip-partition-check`.

---

## 3. Files Changed on `feature/m3-six-attack-redesign`

- **Added (config consistency & validation):**
  - `src/hatfl/utils/experiment_config.py`
  - `scripts/validate_experiment_config.py`
  - `tests/test_experiment_config.py`
  - `docs/release/MNIST_M3_RELEASE_AUDIT.md`
- **Modified (config consistency & docs):**
  - `configs/mnist_federated.yaml`
  - `configs/mnist_m3_six_attacks.yaml`
  - `src/hatfl/utils/__init__.py`
  - `src/hatfl/data/mnist.py` (stale CSV pruning when `overwrite=True`)
  - `src/hatfl/attacks/six_attacks.py`
  - `src/hatfl/federated/m3_six_attack_runner.py`
  - `src/hatfl/federated/mnist_simulation.py`
  - `scripts/inspect_mnist.py`
  - `scripts/generate_m3_visual_and_scaling_evidence.py`
  - `tests/test_m3_six_attacks.py`
  - `README.md`, `PROJECT_CONTEXT.md`
- **Earlier feature-branch work included in this release merge:**
  - HAM10000 active-codebase removal (22 tracked files removed; shared helpers moved to `src/hatfl/data/common.py`).
  - MNIST M1/M2/M3/M3A implementation and redesigned 18-condition M3 six-attack suite (`C1`–`C6`, `A1`–`A6`, `J1`–`J6`).

---

## 4. Verification Results (Pre-Merge, `feature/m3-six-attack-redesign`)

| Check | Command | Result |
|---|---|---|
| Ruff | `.\.venv\Scripts\ruff.exe check src scripts tests` | **`All checks passed!` (`EXIT=0`)** |
| Env Verify | `.\.venv\Scripts\python.exe scripts\verify_environment.py` | **`PASSED` (`EXIT=0`, 10 YAML configs, CUDA RTX A4000)** |
| Config Full | `.\.venv\Scripts\python.exe scripts\validate_experiment_config.py --mode full` | **`CONFIG_VALIDATION_PASSED` (`EXIT=0`, 20c / 42,000 / dup=0)** |
| Config Smoke | `.\.venv\Scripts\python.exe scripts\validate_experiment_config.py --mode smoke` | **`CONFIG_VALIDATION_PASSED` (`EXIT=0`, 3c / 2r override)** |
| Config Negative | `.\.venv\Scripts\python.exe scripts\validate_experiment_config.py --mode full --clients 10` | **`[FAIL]` as expected (`EXIT=1`, 10 vs 20 mismatch caught)** |
| Pytest | `.\.venv\Scripts\pytest.exe -v` | **`46 passed, 0 failed, 2 warnings` (`EXIT=0`, 131.56s)** |
| Checksum Audit | `pre_config_audit_checksums.json` (`74` files) | **Verified below (0 unexpected mutations)** |

---

## 5. Known Warnings & Limitations

- Two benign Click/Typer deprecation warnings appear in `pytest` output (`click.utils.get_binary_stream` / `get_text_stream`).
- Native Windows Ray worker shutdown occasionally prints an experimental Windows `access violation` warning in `(raylet)` during teardown; zero training/client failures occurred across all smoke and full runs (`client_failures = 0`).
- `PyWavelets` installed version is `1.8.0` (used starting in Milestone 4, not yet implemented).
- Historical archived docs (`CHANGELOG.md`, `docs/deliverables.md`, `docs/experiments.md`, `docs/milestone_0_to_3_summary.md`) retain read-only historical references to prior releases (`v0.1`–`v0.4a`).
- Single seed (`42`), single active dataset (`MNIST`), `5` communication rounds; future datasets (CIFAR-10/100, multi-hospital medical dataset) are not yet integrated.

---

## 6. Release Decision

**`READY FOR MERGE TO main AND TAG v0.3-mnist-attacks`** (no Milestone 4 work started; no immutable deliverable branch created).
