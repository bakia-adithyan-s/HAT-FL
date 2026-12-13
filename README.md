# HAT-FL

**HAT-FL: Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning**

> **Project Status:**
> - **Milestone 0 (Project Foundation):** Complete and released (`v0.1-foundation`)
> - **Milestone 1 (HAM10000 Dataset Preparation):** Complete and released (`v0.2-ham10000`)
> - **Milestone 2 (Flower Federated Learning Baseline):** Complete and released (`v0.3-fl-baseline`)
> - **Milestone 3 (Joint Data & Model Backdoor Attacks):** Complete and released (`v0.4-backdoor-attacks`)
> - **Milestone 3A (TSF-Inspired Attack Generalization):** Complete on `feature/attack-generalization`, pending review/release (`v0.4a-attack-generalization`)
>
> Defense and blockchain research modules remain **scaffolded only** and intentionally not yet implemented.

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

## 4. Dependency Management & Installation Procedure

HAT-FL separates dependency specification across three files with distinct roles:

| File | Purpose |
|---|---|
| [`pyproject.toml`](pyproject.toml) | Package metadata, tool config (`pytest`, `ruff`), and direct runtime + `[dev]` dependency bounds (index-agnostic, no `+cu128` local wheel tags). |
| [`requirements.txt`](requirements.txt) | Reproducible curated environment manifest pinned to the confirmed Windows + CUDA 12.8 setup (`Python 3.11.9`, `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `flwr==1.46.0`, `ray==2.56.0`, etc.). |
| [`requirements-lock.txt`](requirements-lock.txt) | Exact `pip freeze` lockfile of all direct and transitive packages in the verified `.venv`. |

### Recommended Reproduction Procedure (Windows, Python 3.11.9)

```powershell
# 1. Create and activate a Python 3.11.9 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install curated environment dependencies (requires PyTorch cu128 wheel index for +cu128 builds)
python -m pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

# 3. Install the local hatfl package in editable mode without altering pinned versions
pip install --no-deps --no-build-isolation -e .
```

*(For bit-for-bit transitive reproduction, substitute `-r requirements-lock.txt` with `--extra-index-url https://download.pytorch.org/whl/cu128` in step 2.)*

---

## 5. Quick Start (Foundation Verification)

Use the existing project virtual environment (`.venv`):

```powershell
# Verify required packages, optional CUDA, imports, external paths, and YAML configs
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run all unit & synthetic simulation tests
.\.venv\Scripts\pytest.exe

# Run Flower FedAvg 3-client, 2-round smoke test (HAM10000)
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode smoke

# Run full 20-client, 5-round Flower FedAvg baseline (HAM10000)
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode full --rounds 5

# Run Milestone 3 attack smoke tests (E0..E3, 3 clients, 2 rounds)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment all --mode smoke

# Run Milestone 3A attack generalization data-only smoke tests (A1..A3, 3 clients, 2 rounds)
.\.venv\Scripts\python.exe scripts\run_attack_generalization.py --experiment all_data --mode smoke

# Run Milestone 3A matched clean controls + data-only / joint runs (requires --run-name if reusing C1..C3/A1..A3)
.\.venv\Scripts\python.exe scripts\run_attack_generalization.py --experiment A4 --mode full --run-name repro_A4_random_patch_joint

# Run Milestone 3 controlled attack experiments (E0..E3 reference baseline; requires --run-name since attack_E0..E3 are protected)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode full --rounds 5 --run-name repro_attack_E3_joint
```

Workflow reminder: `feature branch → main → immutable deliverable branch + annotated tag`. See [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) for the milestone plan and [docs/deliverables.md](docs/deliverables.md) for deliverable snapshot details.
