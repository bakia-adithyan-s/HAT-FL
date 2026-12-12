# HAT-FL Project Context

## 1. Project Overview

**Project Title:** HAT-FL – Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning.

**Objective:** Develop a federated learning framework that addresses joint data poisoning and model poisoning backdoor attacks using adaptive multi-resolution data defense, heterogeneity-aware model update analysis, temporal anomaly detection, robust aggregation, and blockchain-based update integrity verification.

## 2. Development Environment

- Operating System: Windows
- Python Version: 3.11.9 (`.venv`)
- IDE: Google Antigravity
- Federated Learning Framework: Flower (`flwr==1.46.0`)
- Simulation Backend: Ray (`ray==2.56.0`)
- Deep Learning Framework: PyTorch (`2.11.0+cu128`, CUDA enabled)
- Initial Model: ResNet18
- Primary Dataset: HAM10000

### Confirmed Flower Compatibility Test

- **Status:** Passed on this Windows workstation.
- **Test Configuration:** 3 simulated clients across 2 federated rounds using `flwr==1.46.0` and `ray==2.56.0`.
- **Policy:** Do not replace Flower or introduce another FL framework without an explicit, documented technical justification.

## 3. Directory Configuration

Project root:
`D:\bakia\projects\HAT-FL`

Dataset directory:
`D:\bakia\datasets\HAM10000`

Experiment results:
`D:\bakia\experiments\HAT-FL`

Model checkpoints:
`D:\bakia\checkpoints\HAT-FL`

All datasets, experiment outputs, and checkpoints must remain outside the Git repository.

Use absolute paths or centralized path configuration (`src/hatfl/utils/paths.py`, using `pathlib.Path` and `.env` overrides) to access these directories.

## 4. Initial Experimental Configuration

These are provisional starting values and may be adjusted after compatibility and resource testing.

- Dataset: HAM10000
- Number of simulated clients: 20
- Initial smoke test: 3 clients
- Initial federated rounds: 2
- Initial model: ResNet18
- Image size: 224 × 224
- Initial local epochs: 1
- Federated aggregation baseline: FedAvg

## 5. Main Research Components

1. Federated learning environment and client simulation.
2. Data poisoning and model poisoning attack simulation.
3. Adaptive multi-resolution data defense using DCT/DWT.
4. Heterogeneity-aware client update analysis.
5. Temporal anomaly detection.
6. Robust aggregation.
7. Blockchain-based update integrity verification using hashing, digital signatures, Merkle trees, and Proof of Authority.
8. Experimental evaluation and ablation studies.

## 6. Important Design Principles

- Raw client training data must remain local to each simulated client.
- Data poisoning is introduced before local model training.
- Model poisoning is introduced after local training and before update transmission.
- Blockchain verification establishes update integrity and origin; it does not prove that an update is benign.
- Performance metrics belong to the evaluation framework, not the operational architecture pipeline.
- Keep the implementation modular, reproducible, and configurable.
- Do not download datasets, checkpoints, or generated experiment outputs into the Git repository.

## 7. Development Rules

- Implement and test one milestone at a time.
- Follow the `feature branch → main → immutable deliverable branch + annotated tag` workflow (with `main` as the integration branch; never use `master`).
- Maintain separate `feature/*` branches for active development (`main` and `feature/project-foundation` currently exist).
- Create an immutable `deliverables/*` branch and annotated tag (starting with `deliverables/00-foundation` / `v0.1-foundation`) only after reviewing and merging the completed feature branch into `main`.
- Never add later development commits to an existing deliverable branch.
- Document important implementation decisions and experimental results.
