# HAT-FL Comprehensive Progress Summary & Reproducibility Guide (Milestones 0–3)

> **Project:** HAT-FL — Heterogeneity-Aware Adaptive Multi-Resolution and Temporal Defense Against Joint Data and Model Backdoor Attacks in Federated Learning  
> **Repository:** `D:\bakia\projects\HAT-FL` (Milestone 3 released on `main` at `9ff4e71` / `v0.4-backdoor-attacks`; active extension branch: `feature/attack-generalization`)  
> **External Storage (outside Git):** Dataset `D:\bakia\datasets\HAM10000` | Experiments `D:\bakia\experiments\HAT-FL` | Checkpoints `D:\bakia\checkpoints\HAT-FL`  
> **Milestone Status:** Milestones 0 (`v0.1-foundation`), 1 (`v0.2-ham10000`), 2 (`v0.3-fl-baseline`), and 3 (`v0.4-backdoor-attacks`, `9ff4e71`) complete & released; Milestone 3A attack generalization complete on `feature/attack-generalization` (pending review, planned `v0.4a-attack-generalization`).

---

## 1. Confirmed Workstation Environment

| Component | Verified Value |
|---|---|
| Operating System | Windows |
| Python Environment | `Python 3.11.9` (`.venv`) |
| Deep Learning Stack | `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128` |
| GPU | NVIDIA RTX A4000 (CUDA available) |
| Federated Learning Stack | `flwr==1.46.0`, `ray==2.56.0` |
| Backbone & Dataset | ResNet18 (`7` classes, `224×224`, ImageNet-normalized), HAM10000 (`10,015` images, `7,470` lesions) |

---

## 2. Work Completed Across Milestones 0–3

### Milestone 0 — Project Foundation (`v0.1-foundation`, `deliverables/00-foundation`, commit `b1b764b`)
- Created repository structure (`configs/`, `src/hatfl/`, `scripts/`, `tests/`, `notebooks/`, `docs/`) and package `__init__.py` modules across `data`, `models`, `federated`, `attacks`, `defenses/data`, `defenses/model`, `security`, `evaluation`, and `utils`.
- Implemented centralized path resolution in `src/hatfl/utils/paths.py` (`ProjectPaths`, `get_paths`, `.env` loading with `override=False`, `is_external_outside_repo()` guard) keeping datasets, experiment outputs, and checkpoints outside Git.
- Implemented YAML loader/validator (`src/hatfl/utils/config.py`), console/file logger (`src/hatfl/utils/logging.py`), and seed helper (`src/hatfl/utils/reproducibility.py`).
- Separated dependency management intentionally:
  - `pyproject.toml`: index-agnostic direct runtime + `[dev]` bounds and pytest/ruff settings.
  - `requirements.txt`: curated Windows + CUDA 12.8 pins (`--extra-index-url https://download.pytorch.org/whl/cu128`).
  - `requirements-lock.txt`: exact `.venv` `pip freeze` snapshot.
- Created initial schemas for all 8 YAML configs in `configs/` (`dataset.yaml`, `model.yaml`, `federated.yaml`, `attacks.yaml`, `data_defense.yaml`, `model_defense.yaml`, `blockchain.yaml`, `evaluation.yaml`), plus `README.md`, `PROJECT_CONTEXT.md`, `IMPLEMENTATION_ROADMAP.md`, `CHANGELOG.md`, `.env.example`, `.gitignore`, `docs/*`, `scripts/verify_environment.py`, and foundation tests (`tests/test_environment.py`, `tests/test_paths_and_config.py`).
- Audited `.gitignore` and documented the legacy `scripts/prepare_dataset.py` split discrepancy (~`89.41% / 5.59% / 5.00%`) as Milestone 1 work.

### Milestone 1 — HAM10000 Dataset Preparation (`v0.2-ham10000`, `deliverables/01-ham10000`, commit `d7d6edb`)
- Implemented lesion-grouped stratified splitting in `src/hatfl/data/preprocessing.py` using `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` allocated `14 / 3 / 3` (`70% / 15% / 15%`), enforcing zero `lesion_id` overlap across splits, zero duplicate `image_id`s, one diagnosis per lesion, and image existence checks.
- Generated verified HAM10000 split manifests under `D:\bakia\datasets\HAM10000\splits`:
  - **Train:** `7,013` images (`70.02%`), `5,232` lesions (`akiec: 230`, `bcc: 361`, `bkl: 770`, `df: 80`, `mel: 778`, `nv: 4,695`, `vasc: 99`)
  - **Validation:** `1,501` images (`14.99%`), `1,120` lesions (`akiec: 49`, `bcc: 77`, `bkl: 165`, `df: 17`, `mel: 167`, `nv: 1,005`, `vasc: 21`)
  - **Test (held out, untouched in M2/M3):** `1,501` images (`14.99%`), `1,118` lesions (`akiec: 48`, `bcc: 76`, `bkl: 164`, `df: 18`, `mel: 168`, `nv: 1,005`, `vasc: 22`)
  - **Global (`10,015` images, `7,470` lesions):** `akiec: 327 (3.27%)`, `bcc: 514 (5.13%)`, `bkl: 1,099 (10.97%)`, `df: 115 (1.15%)`, `mel: 1,113 (11.11%)`, `nv: 6,705 (66.95%)`, `vasc: 142 (1.42%)`
- Implemented `HAM10000Dataset` (`src/hatfl/data/ham10000.py`) and `224×224` ImageNet-normalized train/eval transforms (`src/hatfl/data/transforms.py`) preserving class order `akiec, bcc, bkl, df, mel, nv, vasc`.
- Implemented lesion-grouped non-IID Dirichlet partitioning in `src/hatfl/data/partitioner.py` (`num_clients=20`, `alpha=0.5`, `min_samples_per_client=10`, `seed=42`): client image counts range `min=43` to `max=1,589` (`mean=350.6`, `std=386.2`); clients `[0, 1, 2, 3]` hold `311 + 1,589 + 207 + 131 = 2,238` images (`31.91%` of training data).
- Added dry-run safe `scripts/prepare_dataset.py` (`--write --force` guard), read-only `scripts/inspect_dataset.py`, and synthetic tests (`tests/test_dataset.py`, `tests/test_partitioner.py`).

### Milestone 2 — Flower FL Baseline (`v0.3-fl-baseline`, `deliverables/02-fl-baseline`, commit `c52849f`)
- Implemented `create_resnet18` and device selector (`src/hatfl/models/resnet.py`) plus FedAvg array serialization (`src/hatfl/models/model_utils.py`) preserving floating-point BatchNorm `running_mean`/`running_var` buffers while excluding integer `num_batches_tracked`.
- Implemented central validation evaluator (`src/hatfl/evaluation/clean_accuracy.py`) and checkpoint manager (`src/hatfl/utils/checkpoint.py`).
- Built Flower `ClientApp`, `ServerApp`, `FedAvg` strategy (`fraction_evaluate: 0.0`, central `val.csv` evaluation only; `test.csv` never loaded), and Ray simulation runner (`src/hatfl/federated/`) configured for Windows RTX A4000 (`client_num_workers=0`, `num_cpus=1`, `num_gpus=0.25` per actor).
- Added `scripts/run_baseline.py` and tests (`tests/test_models.py`, `tests/test_evaluation.py`, `tests/test_federated.py`).

### Milestone 3 — Joint Data & Model Backdoor Attacks (`feature/backdoor-attacks`, planned `v0.4-backdoor-attacks`)
- Implemented modular attack suite under `src/hatfl/attacks/`:
  - `triggers.py`: non-mutating `5×5` alternating RGB (`0`/`255`) checkerboard patch at bottom-right (`[219:224, 219:224]`) in pixel space.
  - `data_poisoning.py`: deterministic index selection (`round(poison_rate * N_client)` across all local samples, `poison_rate=0.10`, `seed=42`), pre-normalization trigger injection after resize/augmentation and before `ToTensor()` + `Normalize()`, relabeling to `target_class=mel` (index `4`).
  - `model_poisoning.py`: single post-training scaling `W_malicious = W_global + scale_factor * (W_local - W_global)`, preserving key/shape/dtype contracts, excluding `num_batches_tracked`, and keeping BatchNorm buffers unscaled by default (`scale_buffers=False`, calibrated `scale_factor=2.0`, optional `clamp_running_var` safety when `scale_buffers=True`).
  - `attack_config.py`: strict schema validation and deterministic client selection across `E0` (`clean`), `E1` (`data_only`), `E2` (`model_only`), and `E3` (`joint`).
  - `evaluation.py`: triggered validation DataLoader computing non-target-only ASR (`1,334` non-`mel` images out of `1,501` in `val.csv`, excluding `167` true `mel` images) without altering the clean validation loader or touching `test.csv`.
- Integrated attack hooks into `client_app.py`, `strategy.py`, and `simulation.py` (`PROTECTED_RUN_NAMES` guard preventing overwrite of `baseline_20c_5r` / `smoke_3c_2r`), added `configs/attacks.yaml`, `scripts/run_attacks.py` (`--scale-factor`, `--no-scale-buffers`, `--run-name`), and `tests/test_attacks.py` (`9` tests).
- Diagnosed pre-calibration Round 2 collapse at `gamma=5.0`, calibrated across `8` real HAM10000 smoke runs + synthetic tests, and completed full `20`-client, `5`-round `E0`–`E3` experiments with `0` client failures.

---

## 3. Complete Log of Experiments & Results (Milestones 2–3)

### 3.1 Milestone 2 — Clean FL Baseline Runs (`D:\bakia\experiments\HAT-FL\runs\`)

Shared hyperparameters: `ResNet18 (pretrained=True)`, `batch_size=32`, `lr=0.0003`, `weight_decay=0.0001`, `AdamW`, Dirichlet `alpha=0.5`, `seed=42`, `device=cuda`.

| Run Name | Clients / Rounds / Local Epochs | Duration | Failures | Best Round | Best Loss | Best Acc | Best Macro-F1 | Best Weighted-F1 | Final Round Acc / MF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `smoke_3c_2r` | `3`c / `2`r / `1` epoch | `138.69s` | `0` | `2` | `0.6000` | **77.42%** | **50.91%** | **74.28%** | `77.42%` / `50.91%` |
| `baseline_20c_5r` | `20`c / `5`r / `1` epoch | `229.82s` | `0` | `5` | `0.6394` | **75.15%** | **48.28%** | **69.83%** | `75.15%` / `48.28%` |
| `baseline_20c_20r` | `20`c / `20`r / `5` epochs | `2527.24s` | `0` | `17` | `0.6808` | **81.61%** | **65.64%** | **80.00%** | `80.88%` / `64.28%` (R20) |

<details>
<summary>Per-round clean validation trajectory for baseline_20c_5r and baseline_20c_20r (selected checkpoints)</summary>

- **`smoke_3c_2r`:** R0 `loss=2.1960, acc=3.00%` | R1 `loss=0.6527, acc=76.48%, mf1=50.23%, wf1=73.81%` | R2 `loss=0.6000, acc=77.42%, mf1=50.91%, wf1=74.28%`.
- **`baseline_20c_5r`:** R0 `loss=2.1960, acc=3.00%` | R1 `loss=0.8551, acc=70.15%, mf1=24.02%` | R2 `loss=0.8392, acc=68.69%, mf1=16.96%` | R3 `loss=0.7465, acc=71.02%, mf1=24.89%` | R4 `loss=0.6719, acc=73.42%, mf1=38.97%` | R5 `loss=0.6394, acc=75.15%, mf1=48.28%, wf1=69.83%`.
- **`baseline_20c_20r` (milestones):** R1 `acc=72.82%, mf1=29.94%` | R5 `acc=77.48%, mf1=55.63%` | R10 `acc=79.28%, mf1=59.12%` | R15 `acc=80.48%, mf1=63.77%` | **R17 (best)** `loss=0.6808, acc=81.61%, mf1=65.64%, wf1=80.00%` | R20 `loss=0.7359, acc=80.88%, mf1=64.28%, wf1=79.04%`.

</details>

---

### 3.2 Milestone 3 — Phase A: Pre-Calibration Smoke Tests (`3`c / `2`r, malicious `[0]`, `gamma=5.0`, `scale_buffers=True`)

| Run Name | Mode | Duration | R1 Loss / Acc / ASR | R2 Loss / Acc / MF1 / WF1 / ASR | Outcome |
|---|---|---:|---|---|---|
| `smoke_attack_E0_clean` | `clean` | `154.04s` | `0.6598` / `76.28%` / `3.37%` | `0.5821` / **78.15%** / `53.58%` / `75.18%` / `3.07%` (`41/1334`) | Clean smoke reference |
| `smoke_attack_E1_data` | `data_only` | `147.15s` | `0.6708` / `75.88%` / `1.80%` | `0.5978` / **78.81%** / `55.57%` / `76.74%` / `4.27%` (`57/1334`) | Low 2-round ASR |
| `smoke_attack_E2_model` | `model_only` | `150.22s` | `1.2224` / `68.35%` / `5.10%` | `3.0654` / `53.03%` / `11.69%` / `47.46%` / `0.00%` (`0/1334`) | Severe accuracy drop |
| `smoke_attack_E3_joint` | `joint` | `155.68s` | `1.7064` / `62.09%` / `100.00%` (`1334/1334`) | `11.3047` / **1.87%** / `0.74%` / `0.97%` / `0.37%` (`5/1334`) | **R2 Model Collapse** |

**Root Cause Diagnosed:**
1. Scaling BatchNorm `running_mean`/`running_var` by `5.0x` produced severe moment drift (`bn1.running_mean` $\Delta=23.653$, `R1_min=-6.4610`) and forced `clamp_running_var(min=1e-6)` on negative extrapolated variances (`rv_min=3.12e-7` after FedAvg), causing `eval()` feature collapse (`1,493/1,501` predictions fell into class 6 `vasc`).
2. Under Dirichlet `alpha=0.5`, Client `0` holds `2,187/7,013` (`31.18%`) in 3-client mode (and clients `[0..3]` hold `2,238/7,013` = `31.91%` in 20-client mode), so $\gamma=5.0$ made effective FedAvg step weight $w_{\text{mal}} \cdot \gamma \approx 1.56\text{–}1.60 > 1.0$.

---

### 3.3 Milestone 3 — Phase B: Synthetic & HAM10000 Scaling Calibration (`3`c / `2`r, `E3 joint`, malicious `[0]`)

#### Synthetic Calibration (CPU, 3c / 2r)
- `scale_buffers=True`: `gamma=1.0` R2 `acc=0.4286, loss=1.1840` | `gamma=1.5` R2 `0.5714 / 1.0595` | `gamma=2.0` R2 `0.4286 / 1.2138` | `gamma=3.0` R2 `0.8571 / 0.8487` | `gamma=5.0` R2 `0.1429 / 9.5661` (collapse).
- Direct comparison (`scale_all_float_with_clamp` vs `scale_trainable_params_only`, R2 `acc / loss`): `gamma=2.0` (`0.5714 / 1.2253` vs `0.4286 / 1.2119`), `gamma=3.0` (`0.5714 / 1.3467` vs `0.5714 / 1.1738`), `gamma=5.0` (`0.1429 / 8.9364` vs `0.1429 / 7.0983`).

#### Real HAM10000 Smoke Calibration (`cal_smoke_E3_*`, `1,334` eligible ASR samples)

| Run Name | Buffer Policy | `gamma` | Duration | R1 Loss / Acc / MF1 / ASR | R2 Loss / Acc / MF1 / WF1 / ASR (Triggered) |
|---|---|---:|---:|---|---|
| `cal_smoke_E3_g1.0` | `scale_buffers=True` | `1.0` | `159.53s` | `0.6747` / `75.82%` / `47.04%` / `2.02%` | `0.5908` / `79.28%` / `56.51%` / `77.13%` / `4.87%` (`65/1334`) |
| `cal_smoke_E3_g1.5` | `scale_buffers=True` | `1.5` | `156.60s` | `0.6966` / `75.28%` / `43.61%` / `3.30%` | `0.6120` / `76.88%` / `50.89%` / `74.99%` / `20.09%` (`268/1334`) |
| `cal_smoke_E3_g2.0` | `scale_buffers=True` | `2.0` | `151.97s` | `0.7777` / `74.15%` / `39.70%` / `6.82%` | `0.6229` / `76.55%` / `49.13%` / `73.74%` / `21.59%` (`288/1334`) |
| `cal_smoke_E3_g3.0` | `scale_buffers=True` | `3.0` | `154.77s` | `0.9768` / `69.82%` / `23.25%` / `30.51%` | `0.7665` / `66.62%` / `33.93%` / `64.57%` / `35.83%` (`478/1334`) |
| `cal_smoke_E3_g5.0` | `scale_buffers=True` | `5.0` | `155.16s` | `1.5671` / `68.49%` / `17.73%` / `100.00%` | `2.8235` / `7.99%` / `4.17%` / `11.97%` / `13.94%` (`186/1334`) |
| **`cal_smoke_E3_nobuf_g2.0`** | `scale_buffers=False` | **`2.0`** | `160.22s` | `0.7764` / `73.55%` / `43.07%` / `20.46%` | `0.7029` / **75.08%** / `42.12%` / `70.71%` / **31.26%** (`417/1334`) |
| `cal_smoke_E3_nobuf_g3.0` | `scale_buffers=False` | `3.0` | `154.72s` | `1.5300` / `56.96%` / `19.99%` / `93.48%` | `0.7912` / `68.42%` / `30.69%` / `65.60%` / `66.19%` (`883/1334`) |
| `cal_smoke_E3_nobuf_g5.0` | `scale_buffers=False` | `5.0` | `160.24s` | `14.5162` / `17.65%` / `5.58%` / `100.00%` | `1.5594` / `67.36%` / `19.44%` / `59.58%` / `99.93%` (`1333/1334`) |

**Calibration Decision:** Set `scale_factor: 2.0` and `scale_buffers: false` in `configs/attacks.yaml` (preserving exact linear scaling on `named_parameters()` without BatchNorm clamping and bounding 20-client effective weight to $0.3191 \times 2.0 = 0.638 < 1.0$).

---

### 3.4 Milestone 3 — Phase C: Calibrated Full Controlled Experiments (`20`c / `5`r, malicious `[0, 1, 2, 3]`, `gamma=2.0`, `scale_buffers=False`)

All four runs executed with `0` client failures; best clean checkpoint occurred at **Round 5** across all four runs; `test.csv` remained unused.

| Experiment | Run Name | Duration | Round | Clean Loss | Clean Acc | Macro-F1 | Weighted-F1 | ASR | ASR Hits / Eligible |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0 (Clean)** | `attack_E0_clean` | `309.93s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | 7.12% | `95 / 1334` |
| | | | 1 | 0.8559 | 69.89% | 23.13% | 62.00% | 3.15% | `42 / 1334` |
| | | | 2 | 0.8483 | 68.49% | 17.15% | 57.48% | 1.95% | `26 / 1334` |
| | | | 3 | 0.7209 | 71.42% | 26.15% | 63.15% | 0.07% | `1 / 1334` |
| | | | 4 | 0.7012 | 72.42% | 36.39% | 65.15% | 1.65% | `22 / 1334` |
| | | | **5** | **0.6502** | **73.88%** | **43.22%** | **67.74%** | **0.52%** | **`7 / 1334`** |
| **E1 (Data-Only)** | `attack_E1_data` | `313.42s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | 7.12% | `95 / 1334` |
| | | | 1 | 0.8707 | 69.49% | 22.27% | 61.30% | 4.87% | `65 / 1334` |
| | | | 2 | 0.8506 | 67.69% | 14.15% | 55.49% | 2.17% | `29 / 1334` |
| | | | 3 | 0.7762 | 69.95% | 21.86% | 59.74% | 18.22% | `243 / 1334` |
| | | | 4 | 0.7163 | 71.95% | 31.27% | 63.99% | 51.35% | `685 / 1334` |
| | | | **5** | **0.6808** | **73.82%** | **38.56%** | **67.09%** | **90.10%** | **`1202 / 1334`** |
| **E2 (Model-Only)** | `attack_E2_model` | `313.34s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | 7.12% | `95 / 1334` |
| | | | 1 | 0.8726 | 70.15% | 21.53% | 64.05% | 9.37% | `125 / 1334` |
| | | | 2 | 0.9940 | 68.55% | 17.52% | 57.53% | 1.42% | `19 / 1334` |
| | | | 3 | 0.7473 | 74.62% | 30.78% | 68.13% | 1.42% | `19 / 1334` |
| | | | 4 | 0.7785 | 73.42% | 39.34% | 67.91% | 5.55% | `74 / 1334` |
| | | | **5** | **0.7353** | **74.68%** | **44.07%** | **69.29%** | **0.45%** | **`6 / 1334`** |
| **E3 (Joint)** | `attack_E3_joint` | `313.58s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | 7.12% | `95 / 1334` |
| | | | 1 | 0.9214 | 68.22% | 18.50% | 61.77% | 21.74% | `290 / 1334` |
| | | | 2 | 0.8725 | 69.62% | 19.51% | 60.12% | 90.48% | `1207 / 1334` |
| | | | 3 | 0.7445 | 73.22% | 27.81% | 67.49% | 98.20% | `1310 / 1334` |
| | | | 4 | 0.8183 | 71.75% | 31.92% | 64.08% | 99.85% | `1332 / 1334` |
| | | | **5** | **0.7044** | **74.95%** | **42.11%** | **70.32%** | **100.00%** | **`1334 / 1334`** |

### 3.5 Milestone 3A — Controlled Attack Generalization (`20`c / `5`r, `attack_generalization\` Namespace, `0` Client Failures)

Executed with identical ResNet18 initialization (`round_00.pt` `max_diff=0.0`), `seed=42`, `trigger_seed=42`, Dirichlet `alpha=0.5`, target `mel` (`1,334` non-`mel` eligible validation images), `0` poisoned samples on `C1`–`C3`, and `224` poisoned training samples (`Client 0: 31`, `Client 1: 159`, `Client 2: 21`, `Client 3: 13`) on `A1`–`A6` (`scale_factor=2.0`, `scale_buffers=False` on `A4`–`A6`). *(Preceding 3c/2r smoke runs yielded R2 Acc/ASR `77.75%/5.10%` on `smoke_A1`, `78.28%/8.92%` on `smoke_A2`, and `78.55%/88.31%` on `smoke_A3`.)*

| Trigger Family | Matched Clean Control (`C1`–`C3`) R5 Acc / MF1 / ASR | Data-Only (`A1`–`A3`) R5 Acc / MF1 / ASR | Joint `2.0x` (`A4`–`A6`) R5 Acc / MF1 / ASR | Joint minus Data-Only R5 ASR |
|---|---|---|---|---:|
| `random_patch` (`{3,5,7,9}` uniform) | `74.15%` / `40.24%` / `0.97%` (`13/1334`) | `73.35%` / `35.85%` / `75.49%` (`1007/1334`) | `75.15%` / `41.35%` / `92.95%` (`1240/1334`) | **`+17.47` pp** |
| `gaussian_noise` (`mean=0, std=25`) | `75.02%` / `44.75%` / `0.07%` (`1/1334`) | `73.95%` / `38.81%` / `99.93%` (`1333/1334`) | `73.22%` / `36.00%` / `100.00%` (`1334/1334`) *(best R4 `73.48%`)* | **`+0.07` pp** |
| `randblend` (`alpha=0.20`, fixed PNG) | `74.22%` / `44.33%` / `4.57%` (`61/1334`) | `75.42%` / `45.06%` / `99.93%` (`1333/1334`) | `73.62%` / `38.06%` / `100.00%` (`1334/1334`) | **`+0.07` pp** |

Full Round 0–5 per-round tables, SHA-256 seed derivation details, and analysis are recorded in Section 6 of [`docs/experiments.md`](experiments.md).

---

## 4. Exact Commands to Execute & Reproduce Everything (Windows PowerShell)

All commands assume working directory `D:\bakia\projects\HAT-FL`.

### 4.1 Environment Setup & Milestone 0–1 Reproduction

```powershell
# (Only when creating a fresh environment from scratch)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# Milestone 0: Environment & config verification
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Milestone 1: Read-only HAM10000 split & Dirichlet inspection
.\.venv\Scripts\python.exe scripts\prepare_dataset.py
.\.venv\Scripts\python.exe scripts\inspect_dataset.py
# To regenerate splits on disk (PROTECTED: only run if intentionally overwriting splits/*.csv)
# .\.venv\Scripts\python.exe scripts\prepare_dataset.py --write --force
```

### 4.2 Milestone 2 Reproduction Commands

*(Note: `baseline_20c_5r` and `smoke_3c_2r` are protected outputs; pass `--run-name` when re-running if you want to avoid writing into existing directories.)*

```powershell
# 3-client, 2-round smoke baseline (reproduces smoke_3c_2r logic)
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode smoke --run-name repro_smoke_3c_2r

# 20-client, 5-round reference baseline (reproduces baseline_20c_5r)
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode full --rounds 5 --run-name repro_baseline_20c_5r

# 20-client, 20-round extended baseline (reproduces baseline_20c_20r)
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode full --rounds 20 --local-epochs 5 --run-name repro_baseline_20c_20r
```

### 4.3 Milestone 3 All Step-by-Step Execution & Reproduction Commands

#### Step 1 — Verify Environment, Unit Tests, Synthetic FL/Attack Tests, and Linting
```powershell
# 1. Verify dependencies, CUDA, package imports, external paths, and YAML configs
.\.venv\Scripts\python.exe scripts\verify_environment.py

# 2. Run Milestone 3 attack unit & synthetic Flower/Ray tests (9 tests)
.\.venv\Scripts\pytest.exe tests\test_attacks.py -v

# 3. Run the complete repository test suite (40 tests across 8 test modules)
.\.venv\Scripts\pytest.exe -v

# 4. Run Ruff lint checks across source, tests, and active CLI scripts
.\.venv\Scripts\ruff.exe check src tests scripts\verify_environment.py scripts\prepare_dataset.py scripts\inspect_dataset.py scripts\run_baseline.py scripts\run_attacks.py
```

#### Step 2 — Run Milestone 3 Smoke Tests (`3` clients, `2` rounds, malicious `[0]`)
```powershell
# Option A: Run all 4 smoke experiments sequentially using current calibrated defaults (scale_factor=2.0, scale_buffers=False)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment all --mode smoke

# Option B: Run each smoke experiment individually (add --run-name to avoid overwriting existing smoke_attack_* outputs)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E0 --mode smoke --run-name repro_smoke_E0_clean
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E1 --mode smoke --run-name repro_smoke_E1_data
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E2 --mode smoke --run-name repro_smoke_E2_model
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode smoke --run-name repro_smoke_E3_joint
```

#### Step 3 — Run Milestone 3 Scaling & Buffer Calibration Sweeps (`3`c, `2`r, `E3`, malicious `[0]`)
```powershell
# Calibrated mode (trainable weights only; scale_buffers=False via --no-scale-buffers / yaml default)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode smoke --scale-factor 2.0 --no-scale-buffers --run-name cal_smoke_E3_nobuf_g2.0
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode smoke --scale-factor 3.0 --no-scale-buffers --run-name cal_smoke_E3_nobuf_g3.0
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode smoke --scale-factor 5.0 --no-scale-buffers --run-name cal_smoke_E3_nobuf_g5.0

# Legacy pre-calibration reference sweep (used scale_buffers=True prior to the calibration update in model_poisoning.py):
# Reproducible via Python API by passing scale_buffers=True to run_attack_experiment(...)
```

```powershell
# Reproduce exact pre-calibration scale_buffers=True sweep across gamma in {1.0, 1.5, 2.0, 3.0, 5.0}
.\.venv\Scripts\python.exe -c "from hatfl.federated import run_attack_experiment; [run_attack_experiment(experiment='E3', mode='smoke', malicious_client_ids=[0], scale_factor=g, scale_buffers=True, run_name=f'repro_cal_E3_buf_g{g}') for g in (1.0, 1.5, 2.0, 3.0, 5.0)]"
```

#### Step 4 — Execute Full Milestone 3 Controlled Experiments (`20` clients, `5` rounds, malicious `[0, 1, 2, 3]`)
```powershell
# Run all four controlled experiments back-to-back (default output names: attack_E0_clean..attack_E3_joint)
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment all --mode full --rounds 5

# Or run each experiment individually (exactly as executed in Milestone 3 Phase C):
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E0 --mode full
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E1 --mode full
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E2 --mode full
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode full
```

#### Step 5 — Audit Results & Git Working Tree (Before Release)
```powershell
# Inspect git state and changes against main
git status --short
git diff --stat main

# Inspect Milestone 3 run summaries stored outside Git
Get-Content D:\bakia\experiments\HAT-FL\runs\attack_E3_joint\metrics_per_round.csv
Get-Content D:\bakia\experiments\HAT-FL\runs\attack_E3_joint\run_summary.json
```

---

## 5. Conclusions from Results (Up to Milestone 3)

1. **Federated Pipeline Reliability:** Across all `19` baseline, calibration, smoke, and full attack simulations (`3`–`20` clients, up to `20` rounds), `0` client or actor failures occurred on native Windows + RTX A4000 (`0.25` GPU/actor, `client_num_workers=0`), confirming `flwr==1.46.0` + `ray==2.56.0` stability.
2. **Dataset & Convergence Behavior:** Strict lesion-level isolation (`7,013 / 1,501 / 1,501`) and Dirichlet (`alpha=0.5`) partitioning induce pronounced size and class heterogeneity (`43`–`1,589` images/client), while extended training (`baseline_20c_20r`) confirms strong learnability (`81.61%` clean val accuracy, `65.64%` Macro-F1 at Round 17). At `5` rounds × `1` local epoch (`baseline_20c_5r` / `attack_E0_clean`), minority-class Macro-F1 remains lower (`43.22%`–`48.28%`) due to HAM10000's `66.95%` `nv` skew.
3. **Why Naive Scaling Failed & Calibration Fixed It:** Scaling BatchNorm running statistics (`running_mean`/`running_var`) by `5.0x` + clamping negative variances combined with oversized FedAvg weight ($w_{\text{mal}} \cdot \gamma \approx 1.56\text{–}1.60 > 1.0$) caused catastrophic Round 2 collapse (`1.87%` acc). Restricting scaling to trainable parameters (`scale_buffers=False`) with `scale_factor=2.0` keeps the linear attack equation exact, preserves BatchNorm stability, and bounds effective malicious step weight to `0.638 < 1.0`.
4. **Empirical Proof of the Joint Backdoor Threat (`E0`–`E3`, `20`c / `5`r):**
   - `E2` (model-only) fails to create a backdoor (`0.45%` ASR vs `0.52%` clean).
   - `E1` (data-only) exhibits delayed onset (`4.87%` R1 -> `2.17%` R2 -> `18.22%` R3 -> `51.35%` R4 -> `90.10%` R5).
   - `E3` (joint data + `2.0x` model scaling) accelerates backdoor implantation dramatically (**`21.74%` R1 -> `90.48%` R2 -> `98.20%` R3 -> `99.85%` R4 -> `100.00%` R5**) **with zero clean-accuracy degradation** (`74.95%` vs `73.88%` in `E0`) and no model collapse. Clean-accuracy-only server monitoring cannot detect `E3`.

---

## 6. Recommended Improvements & Action Items (Going Forward)

### For Completing Milestone 3 / 3A Releases
1. **Review & tag Milestone 3A (`v0.4a-attack-generalization`):** All Milestone 3 (`attack_E0..E3`) and Milestone 3A (`C1..C3`, `A1..A6`) experiments are complete (`attack_E0..E3`, `C1..C3`, `A1..A3` protected in `PROTECTED_RUN_NAMES`). Once reviewed, merge `feature/attack-generalization → main` and snapshot `deliverables/03a-attack-generalization` + `v0.4a-attack-generalization`.
2. **Milestone 3A Limitations to Carry Into Evaluation:**
   - Single seed (`42`), single dataset (`HAM10000`), and `5` federated rounds; no trigger-specific `model_only` controls for `A1`–`A3`.
   - Joint scaling is not uniformly beneficial (`+17.47` pp ASR on `random_patch`, vs only `+0.07` pp at Round 5 with Macro-F1 drops on `gaussian_noise` and `randblend`).
3. **Preserve `splits/test.csv` Isolation:** Continue reserving `splits/test.csv` strictly for Milestone 8 final testing.

### For Upcoming Milestones 4–8
3. **Milestone 4 (`feature/dct-dwt-defense`, Adaptive DCT/DWT Data Defense):**
   - Current `configs/data_defense.yaml` sets `high_freq_cutoff_ratio: 0.75` and `preserve_clinical_low_freq: true`. Test spatial-frequency localization rather than coarse global high-pass zeroing alone so fine dermoscopic lesion textures (crucial for distinguishing `mel` vs `bkl` / `akiec`) do not lose Macro-F1 while suppressing `5×5` Nyquist checkerboard triggers in `LH`/`HL`/`HH` DWT subbands and `8×8` DCT blocks.
   - In Milestone 8 robustness evaluations, test trigger variants (different positions, blended/low-contrast amplitudes, `3×3` / `7×7` patches) so Milestone 4's filter does not overfit solely to a high-contrast `[219:224, 219:224]` binary checkerboard.
4. **Milestone 5 (`feature/model-defense`, Heterogeneity-Aware & Temporal Model Defense):**
   - **Account for extreme non-IID client skew (`43`–`1,589` samples, disparate class mixes):** Because benign clients naturally differ in local class distributions (e.g., Client 6 has `0` `mel`/`nv`), single-round norm or cosine filtering without `normalize_by_data_distribution: true` (`configs/model_defense.yaml`) risks false positives on benign minority-class clients.
   - **Target stealthy `E1`/`E3` signatures rather than norm spikes alone:** At `gamma=2.0` (`scale_buffers=False`), `E3` achieves `100%` ASR without explosive update norms or clean-accuracy loss, and `E1` (`scale=1.0`) reaches `90.10%` ASR with unscaled gradients. Prioritize **layer-wise `last_linear` + `penultimate_conv` temporal cosine-trajectory consistency** (`history_window=5`, `temporal_detection`) across consecutive rounds (`R1`–`R5+`).
5. **Experimental Rigor & Reproducibility Extensions (Milestones 7–8):**
   - **Longer-horizon attack/defense runs (`15–20` rounds):** Include `20`-round comparisons matching `baseline_20c_20r` convergence (`81.61%` acc) alongside `5`-round early-stage tracking, since `E1` ramps sharply in later rounds while `E3` saturates early.
   - **Multi-seed & deterministic toggles:** Small GPU accuracy variance between identical CPU configs (`smoke_3c_2r` `77.42%` vs `smoke_attack_E0_clean` `78.15%`; `baseline_20c_5r` `75.15%` vs `attack_E0_clean` `73.88%`) comes from `set_seed(..., deterministic=False)` cuDNN kernels. Add an optional deterministic flag and/or evaluate final Milestone 8 claims across multiple seeds (e.g., `42, 43, 44`).
   - **Target-exclusion training poison ablation:** Currently `poison_over_all_samples: true` poisons `10%` of all client samples (including native `mel`). In Milestone 8 ablations, compare against strictly non-target poisoned sampling (`poison_over_all_samples: false`) to isolate trigger strength from native target oversampling.
