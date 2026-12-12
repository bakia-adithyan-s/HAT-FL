# HAT-FL

**HAT-FL: Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning**

> **Project Status:** Milestone 0 — Project Foundation (`feature/project-foundation`).  
> Research modules (dataset loaders, federated training, backdoor attacks, DCT/DWT data defenses, heterogeneity-aware/temporal model defenses, blockchain verification, and evaluation metrics) are **scaffolded only** and intentionally not yet implemented.

---

## 1. Confirmed Environment & Runtime Verification

| Component | Confirmed Version / Value |
|---|---|
| Operating System | Windows |
| Python | 3.11.9 (`.venv`) |
| PyTorch | `2.11.0+cu128` (CUDA available) |
| TorchVision | `0.26.0+cu128` |
| Flower (`flwr`) | `1.46.0` |
| Ray | `2.56.0` |
| Initial Backbone | ResNet18 |
| Primary Dataset | HAM10000 |

### Flower Compatibility Confirmation

Flower (`flwr==1.46.0`) with Ray (`ray==2.56.0`) has already **passed a three-client, two-round simulation test on this Windows machine**. Flower is the fixed federated learning framework for HAT-FL.

---

## 2. Directory Layout & External Storage Policy

All datasets, experiment outputs, and model checkpoints are stored **outside** the Git repository and configured via `pathlib.Path` in [`src/hatfl/utils/paths.py`](src/hatfl/utils/paths.py) (with optional overrides via `.env` / environment variables):

```text
D:\bakia\
├── projects\HAT-FL\        # Git-tracked source code, configs, docs, tests
├── datasets\HAM10000\      # Raw dataset, extracted images, lesion-safe splits (excluded from Git)
├── experiments\HAT-FL\     # Experiment logs, metrics, plots, reports (excluded from Git)
└── checkpoints\HAT-FL\     # Saved model weights and FL round checkpoints (excluded from Git)
```

---

## 3. Repository Structure

```text
HAT-FL/
├── README.md
├── PROJECT_CONTEXT.md
├── IMPLEMENTATION_ROADMAP.md
├── CHANGELOG.md
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── .env.example
├── configs/                # YAML configs for dataset, model, FL, attacks, defenses, security, eval
├── src/hatfl/              # Package root (utils implemented for foundation; research packages scaffolded)
├── scripts/                # Standalone helper & verification scripts
├── tests/                  # Automated tests (foundation tests active)
├── notebooks/              # Reserved for exploratory & result notebooks
└── docs/                   # Architecture, dataset, experiment, and deliverable documentation
```

---

## 4. Quick Start (Foundation Verification)

Use the project virtual environment (`.venv`):

```powershell
# Verify Python, PyTorch, Flower, Ray, external paths, and YAML configs
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run foundation unit tests
.\.venv\Scripts\pytest.exe
```

See [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) for the milestone plan and [docs/deliverables.md](docs/deliverables.md) for the Git branching and immutable deliverable snapshot workflow.
