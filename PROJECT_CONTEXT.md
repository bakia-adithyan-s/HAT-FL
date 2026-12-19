# HAT-FL Project Context

## 1. Project Overview

**Project Title:** HAT-FL – Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning.

**Objective:** Develop a federated learning framework addressing joint data poisoning and model poisoning backdoor attacks using adaptive multi-resolution data defense, heterogeneity-aware model update analysis, temporal anomaly detection, robust aggregation, and blockchain-based update integrity verification.

## 2. Development Environment

- Operating System: Windows (native PowerShell)
- Python Version: `3.11.9` (`.venv`)
- Federated Learning Framework: Flower (`flwr==1.46.0`)
- Simulation Backend: Ray (`ray==2.56.0`)
- Deep Learning Framework: PyTorch (`2.11.0+cu128`, CUDA RTX A4000)
- Active Benchmark Dataset: **MNIST** (`28×28` grayscale, `10` classes, `60,000` dev + `10,000` isolated official test)
- Active Model: Randomly initialized native `28×28` ResNet18 (`create_resnet18_mnist`)
- Future Dataset: A multi-hospital medical dataset will be provided and integrated later (schema not yet defined).

## 3. Directory Configuration (External to Git)

- Project root: `D:\bakia\projects\HAT-FL`
- Datasets root: `D:\bakia\datasets` (active MNIST: `D:\bakia\datasets\MNIST`)
- Experiment results: `D:\bakia\experiments\HAT-FL` (active MNIST: `...\mnist\`)
- Model checkpoints: `D:\bakia\checkpoints\HAT-FL` (active MNIST: `...\mnist\`)

All datasets, experiment outputs, and checkpoints must remain outside Git and be resolved via [`src/hatfl/utils/paths.py`](src/hatfl/utils/paths.py).

## 4. Active Experimental Configuration (MNIST)

- **Authoritative source:** `configs/mnist_dataset.yaml` (`num_clients=20`, `dirichlet_alpha=0.5`, `min_samples_per_client=10`, `seed=42`, `1×28×28`, `10` classes)
- **Model/training source:** `configs/mnist_model.yaml` (`local_epochs=1`, `batch_size=32`, `AdamW lr=0.0003, weight_decay=0.0001`)
- **FL execution source:** `configs/mnist_federated.yaml` (`smoke_test_clients=3`, smoke `num_rounds=2`, `full_rounds=5`, `strategy.seed=42`)
- **M3 Six-Attack Suite (`configs/mnist_m3_six_attacks.yaml`):** Inherits all shared dataset/partition/model/FL fields via `src/hatfl/utils/experiment_config.py`; defines `checkerboard`, `random_patch`, `noise`, `randblend`, `wanet`, `sig` × (`clean`, `data_only`, `joint`) = `18` conditions (`C1`–`C6`, `A1`–`A6`, `J1`–`J6`), target digit `"0"`, malicious `[0, 1, 2, 3]`, poison rate `0.10` over non-target samples, model scaling `2.0×` (`scale_buffers=false`).
- **Validation guard:** Full-mode runners validate `D:\bakia\datasets\MNIST\clients\partition_summary.json` and `client_XX.csv` against the active config before starting Ray/Flower (`scripts/validate_experiment_config.py`).

## 5. Development Rules

- Implement and test one milestone at a time on a `feature/*` branch.
- Follow `feature branch → main → immutable deliverable branch + annotated tag`.
- Never rewrite existing immutable `deliverables/*` branches or historical tags.
- Blockchain verification establishes update integrity and origin, **not** benignity.
- Never load the isolated official MNIST test set during training, validation, or tuning.
