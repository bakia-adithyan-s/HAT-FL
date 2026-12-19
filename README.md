# HAT-FL

**HAT-FL: Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning**

> **Active Project Status (`feature/m3-six-attack-redesign`):**
> - **Active Benchmark:** **MNIST** (`28×28` grayscale, `10` classes, `60,000` dev + `10,000` isolated official test) with native `28×28` randomly initialized ResNet18 (`create_resnet18_mnist`).
> - **Future Dataset:** A multi-hospital medical dataset will be integrated later.
> - **Milestones 0–2 (Foundation, MNIST Dataset, Flower Baseline):** Complete and preserved unchanged (`mnist_baseline_20c_5r`: `97.83%` Accuracy, `97.85%` Macro-F1, `97.83%` Weighted-F1).
> - **Milestone 3 (Redesigned Six-Attack Suite):** Implemented and evaluated across `6` trigger families (`checkerboard`, `random_patch`, `noise`, `randblend`, `wanet`, `sig`) × `3` conditions (`C1`–`C6` clean, `A1`–`A6` data-only, `J1`–`J6` joint) = `18` conditions.
> - **Historical Note:** Prior released snapshots (`v0.1-foundation` through `v0.4a-attack-generalization`) remain immutable in Git history; the discontinued dataset loader, configs, scripts, and tests have been removed from the active branch.
> - **Defenses & Security (`M4`–`M6`):** Scaffolded only, not yet implemented.

---

## 1. Confirmed Environment

| Component | Version / Value |
|---|---|
| OS | Native Windows (PowerShell) |
| Python | `3.11.9` (`.venv`) |
| PyTorch / TorchVision | `2.11.0+cu128` / `0.26.0+cu128` (CUDA: NVIDIA RTX A4000) |
| Flower / Ray | `flwr==1.46.0` / `ray==2.56.0` |
| Active Backbone & Dataset | `create_resnet18_mnist` (`1×28×28`, `10` classes), **MNIST** |

---

## 2. External Storage Layout

```text
D:\bakia\
├── projects\HAT-FL\        # Git-tracked code, configs, docs, tests
├── datasets\MNIST\         # Raw IDX, processed arrays, 70/15/15 splits, 20 clients (excluded from Git)
├── experiments\HAT-FL\     # Outputs, figures, CSVs, evidence (active MNIST under mnist\)
└── checkpoints\HAT-FL\     # Saved model weights & round checkpoints (active MNIST under mnist\)
```

---

## 3. Quick Start (Windows PowerShell)

```powershell
# Verify environment, imports, external paths, and YAML configs
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run complete unit & synthetic Flower/Ray test suite
.\.venv\Scripts\ray.exe stop --force 2>$null; .\.venv\Scripts\pytest.exe -v

# Read-only MNIST dataset & partition verification
.\.venv\Scripts\python.exe scripts\prepare_mnist.py
.\.venv\Scripts\python.exe scripts\inspect_mnist.py

# Validate authoritative config & prepared partition WITHOUT starting Flower/Ray
.\.venv\Scripts\python.exe scripts\validate_experiment_config.py --mode full
.\.venv\Scripts\python.exe scripts\validate_experiment_config.py --mode smoke

# Run redesigned M3 six-attack suite (smoke or full; use custom --run-prefix for safe repro)
.\.venv\Scripts\python.exe scripts\run_mnist_m3_six_attacks.py --condition C1 --mode smoke
.\.venv\Scripts\python.exe scripts\run_mnist_m3_six_attacks.py --condition all --mode full
```

---

## 4. Authoritative Configuration Structure

Shared settings are defined once and inherited downstream (conflicts fail immediately via `hatfl.utils.experiment_config`):

- **`configs/mnist_dataset.yaml`** (single source of truth): `dataset.*` (`MNIST`, `1×28×28`, `10` classes), `splits.*` (`70/15/15`), and `partitioning.*` (`num_clients: 20`, `dirichlet_alpha: 0.5`, `min_samples_per_client: 10`, `seed: 42`).
- **`configs/mnist_model.yaml`**: `model.*` (`resnet18_mnist`, cross-checked against dataset geometry) and `training.*` (`adamw`, `lr=0.0003`, `weight_decay=0.0001`, `batch_size=32`, `local_epochs=1`).
- **`configs/mnist_federated.yaml`**: FL execution settings (`smoke_test_clients: 3`, smoke `num_rounds: 2`, `full_rounds: 5`, `strategy.seed: 42`). Does **not** duplicate `num_clients`.
- **`configs/mnist_m3_six_attacks.yaml`**: Attack-specific parameters, 6 triggers, and 18 condition definitions (`C1`–`C6`, `A1`–`A6`, `J1`–`J6`). Inherits `num_clients`, `dirichlet_alpha`, `partition_seed`, `fl_seed`, rounds, smoke overrides, and training hyperparameters automatically.

To intentionally change the full client count: update `partitioning.num_clients` in `configs/mnist_dataset.yaml`, regenerate the partition with `.\.venv\Scripts\python.exe scripts\prepare_mnist.py --write --force` (stale higher-numbered `client_*.csv` files are automatically removed), and run `scripts\validate_experiment_config.py --mode full`. Full-mode runs automatically validate the on-disk partition before starting Ray/Flower and abort on any mismatch.
