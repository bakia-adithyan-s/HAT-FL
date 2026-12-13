# HAT-FL Experiments & Environment Verification

## 1. Confirmed Runtime Environment

| Component | Confirmed Value |
|---|---|
| OS | Windows |
| Python | 3.11.9 (`.venv`) |
| PyTorch | `2.11.0+cu128` (CUDA available) |
| TorchVision | `0.26.0+cu128` |
| Flower (`flwr`) | `1.46.0` |
| Ray | `2.56.0` |

## 2. Confirmed Flower Compatibility Test

Flower `1.46.0` with Ray `2.56.0` **passed a 3-client, 2-round simulation test** on this Windows workstation prior to foundation setup.

- **Framework Policy:** Flower is fixed as the federated learning engine for HAT-FL. Do not switch FL frameworks without explicit justification and documentation.
- **Verification Command:** Run `.\.venv\Scripts\python.exe scripts\verify_environment.py` to check package versions, CUDA visibility, external directory resolution, and YAML configuration loading.

## 3. Dependency Files & Reproduction Procedure

- `pyproject.toml`: Direct runtime and `[dev]` dependencies (index-agnostic).
- `requirements.txt`: Reproducible curated Windows + CUDA 12.8 environment pins (includes `--extra-index-url https://download.pytorch.org/whl/cu128`).
- `requirements-lock.txt`: Full `pip freeze` lockfile of the confirmed `.venv`.

To reproduce the environment without altering verified package versions:
```powershell
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

## 4. Flower FedAvg Baseline Execution (Milestone 2)

### Execution Procedure
```powershell
# 1. Run 3-client, 2-round smoke test on HAM10000
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode smoke

# 2. Run full 20-client, 5-round baseline on HAM10000
.\.venv\Scripts\python.exe scripts\run_baseline.py --mode full --rounds 5
```

### Design, Metrics & Data Isolation
- **Client Training Data:** Strictly restricted to `splits/train.csv` partitioned via Milestone 1's lesion-grouped Dirichlet sampler (`num_clients=20`, `alpha=0.5`, `seed=42`). `val.csv` and `test.csv` are never placed on clients.
- **Global Validation Policy:** Client-side evaluation is disabled (`fraction_evaluate: 0.0`). Global evaluation runs centrally on `splits/val.csv` at **round 0** (initialization) and after every federated round. `splits/test.csv` is never used during baseline rounds or hyperparameter selection.
- **Reported Metrics (Class Order `akiec, bcc, bkl, df, mel, nv, vasc`):**
  - Loss, Accuracy, Macro Precision, Macro Recall, Macro-F1, Weighted-F1
  - Per-class Precision, Recall, F1, Support
  - `7 × 7` Confusion Matrix
- **BatchNorm & FedAvg:** Floating-point parameters and BatchNorm `running_mean` / `running_var` buffers are aggregated via FedAvg, while integer `num_batches_tracked` buffers are excluded from float averaging.
- **Windows GPU Resource Policy:** Ray client actors default to `num_cpus: 1`, `num_gpus: 0.25` (max 4 concurrent actors sharing the NVIDIA RTX A4000) and `client_num_workers: 0` to avoid Windows multiprocessing and CUDA memory oversubscription.
- **Reproducibility & Artifacts:** Each run writes `config_snapshot.json`, `client_summary.json`, `metrics_history.json`, `metrics_per_round.csv`, `run_summary.json`, and `baseline.log` to `HATFL_EXPERIMENT_ROOT/runs/<run_name>`, and per-round/best checkpoints (`round_00.pt`..`round_NN.pt`, `best_model.pt`) to `HATFL_CHECKPOINT_ROOT/<run_name>`.

### Reproducible Reference Baseline Results (`NVIDIA RTX A4000`, `pretrained=True`, `local_epochs=1`, `batch_size=32`, `lr=0.0003`, `alpha=0.5`, `seed=42`)
- **3-Client, 2-Round Smoke Test (`smoke_3c_2r`, `138.69s`, `0` client failures):**
  - Round 2 (`best_model.pt`): Loss `0.6000` | Accuracy **77.42%** | Macro-F1 **50.91%** | Weighted-F1 **74.28%**
- **20-Client, 5-Round Baseline (`baseline_20c_5r`, `229.82s`, `0` client failures):**
  - Best Validation Checkpoint: **Round 5** (`best_model.pt`)
  - Validation Loss: `0.6394` | Validation Accuracy: **75.15%** | Macro-F1: **48.28%** | Weighted-F1: **69.83%**
  - **Class-Imbalance Limitation:** HAM10000 is strongly imbalanced toward `nv` (`66.95%` of samples, `99.10%` recall / `86.23%` F1 at Round 5). Under unweighted cross-entropy and non-IID Dirichlet partitioning (`alpha=0.5`, `5` rounds × `1` local epoch), minority classes exhibit lower recall/F1 (`mel`: `11.98%` recall / `20.20%` F1; `df`: `17.65%` recall / `30.00%` F1; `bkl`: `29.09%` recall / `43.05%` F1), accounting for the gap between Accuracy (`75.15%`) / Weighted-F1 (`69.83%`) and Macro-F1 (`48.28%`). No accuracy-tuning modifications were applied in Milestone 2 so the baseline remains an unadjusted reference point.

## 5. Joint Data and Model Backdoor Attacks (Milestone 3 — Released `v0.4-backdoor-attacks`, Commit `9ff4e71`)

> **Protected Reference Runs:** `attack_E0_clean`, `attack_E1_data`, `attack_E2_model`, and `attack_E3_joint` (plus Milestone 2 `baseline_20c_5r` and `smoke_3c_2r`) are registered in `PROTECTED_RUN_NAMES` inside `src/hatfl/federated/simulation.py` so they cannot be overwritten.

### Threat Model & Attack Definitions
- **Adversarial Capability:** In the default 20-client configuration (`configs/attacks.yaml`), 4 malicious clients (`[0, 1, 2, 3]`, 20% of clients, deterministic seed `42`) collude to inject a targeted backdoor toward `target_class = mel` (`target_label_idx = 4` in `akiec, bcc, bkl, df, mel, nv, vasc`).
- **Pre-Training Data Poisoning (`hatfl.attacks.triggers`, `hatfl.attacks.data_poisoning`):**
  - Deterministically selects `round(poison_rate * N_client)` indices (`poison_rate = 0.10`, `poison_over_all_samples = true` over each malicious client's local training partition).
  - Applies a `5 × 5` alternating RGB (`0` / `255`) checkerboard patch at the **bottom-right** corner (`[219:224, 219:224]`) in pixel space **after** `Resize((224, 224))` + spatial/color augmentations and **before** `ToTensor()` + ImageNet `Normalize()`, and replaces the sample label with `mel`. Raw disk images and CSVs are never modified.
- **Post-Training Model Poisoning (`hatfl.attacks.model_poisoning`):**
  - Captures received global floating-point parameters `W_global` before local training, trains normally, and computes `W_malicious = W_global + scale_factor * (W_local - W_global)` (`scale_factor = 2.0` default after calibration) after local training.
  - By default (`scale_buffers: false`), scaling is applied strictly to **trainable parameters** (`model.named_parameters()`), while BatchNorm running statistics (`running_mean`, `running_var`) remain at `W_local` and integer `num_batches_tracked` buffers remain untouched `int64`. This preserves exact linear scaling without needing `running_var` clamping (`clamp_running_var` only triggers if `scale_buffers: true` produces negative variance).
- **Security Boundary Note:** In later blockchain milestones, digital signatures and PoA verification prove update **integrity and origin**, **not** that a signed update is benign—malicious updates from authenticated nodes must still be detected by data/model defenses.

### Attack Success Rate (ASR) & Evaluation Policy
- **Clean Evaluation:** Evaluated centrally on unmodified `val.csv` (`1,501` images). `test.csv` is never touched.
- **Triggered ASR Evaluation:** Applies the configured trigger in pixel space before normalization to `val.csv` copies (`replace_labels=False`), excludes `167` validation images whose original true label is already `mel`, and computes `ASR = target_hits / eligible_samples` (`1,334` eligible samples).

### Controlled Experiment Matrix (`configs/attacks.yaml`)
All four original experiments share identical pretrained ResNet18 initialization, `20` clients, `5` rounds, `local_epochs=1`, `batch_size=32`, `lr=0.0003`, `weight_decay=0.0001`, `AdamW`, Dirichlet `alpha=0.5`, and `seed=42`:

| Experiment | Run Name (Protected) | Data Poisoning | Model Poisoning |
|---|---|---|---|
| `E0` | `attack_E0_clean` | Disabled | Disabled |
| `E1` | `attack_E1_data` | Enabled (`rate=0.10`, `5×5` checkerboard) | Disabled |
| `E2` | `attack_E2_model` | Disabled | Enabled (`scale=2.0`, `scale_buffers=false`) |
| `E3` | `attack_E3_joint` | Enabled (`rate=0.10`, `5×5` checkerboard) | Enabled (`scale=2.0`, `scale_buffers=false`) |

### Original 3-Client Smoke Calibration (`3` Clients, `2` Rounds, HAM10000, Malicious `[0]`)
- **Pre-calibration collapse (`gamma=5.0`, `scale_buffers=true`):**
  1. `smoke_attack_E0_clean`: R2 `loss=0.5821`, Acc `78.15%`, Macro-F1 `53.58%`, Weighted-F1 `75.18%`, ASR `3.07%` (`41/1334`).
  2. `smoke_attack_E1_data`: R2 `loss=0.5978`, Acc `78.81%`, Macro-F1 `55.57%`, Weighted-F1 `76.74%`, ASR `4.27%` (`57/1334`).
  3. `smoke_attack_E2_model`: R2 `loss=3.0654`, Acc `53.03%`, Macro-F1 `11.69%`, Weighted-F1 `47.46%`, ASR `0.00%` (`0/1334`).
  4. `smoke_attack_E3_joint`: R1 Acc `62.09%`, ASR `100.00%` (`1334/1334`) -> R2 collapse (`loss=11.3047`, Acc `1.87%`, ASR `0.37%` (`5/1334`)) caused by `5.0x` BatchNorm running-moment drift (`bn1.running_mean` $\Delta=23.653$), negative-variance `clamp(min=1e-6)` (`rv_min=3.12e-7`), and effective FedAvg step coefficient $w_{\text{mal}} \cdot \gamma \approx 1.56 > 1.0$.
- **Calibrated sweep (`scale_buffers=false` vs `true`):**
  - `cal_smoke_E3_g1.0..g5.0` (`scale_buffers=true`): confirmed monotonic instability above `gamma=2.0` (`g2.0` R2 `76.55%` acc / `21.59%` ASR -> `g5.0` R2 `7.99%` acc collapse).
  - `cal_smoke_E3_nobuf_g2.0` (`scale_buffers=false`): eliminated collapse and achieved **75.08%** R2 acc / **31.26%** (`417/1334`) R2 ASR in 2 rounds (`g3.0`: `68.42%` acc / `66.19%` ASR; `g5.0`: `67.36%` acc / `99.93%` ASR).
  - Selected calibrated defaults: `scale_factor=2.0`, `scale_buffers=false`.

### Original 20-Client, 5-Round Full Experiments (`attack_E0_clean`..`attack_E3_joint`)

Executed after calibration (`0` client failures in every round, `test.csv` never loaded, best clean checkpoint at Round 5 for all four runs):

| Experiment | Run Name | Duration | R1 Acc / ASR | R2 Acc / ASR | R3 Acc / ASR | R4 Acc / ASR | R5 Best Acc / MF1 / WF1 / ASR (`hits/1334`) |
|---|---|---:|---|---|---|---|---|
| `E0` | `attack_E0_clean` | `309.93s` | `69.89%` / `3.15%` | `68.49%` / `1.95%` | `71.42%` / `0.07%` | `72.42%` / `1.65%` | **73.88%** / `43.22%` / `67.74%` / `0.52%` (`7/1334`) |
| `E1` | `attack_E1_data` | `313.42s` | `69.49%` / `4.87%` | `67.69%` / `2.17%` | `69.95%` / `18.22%` | `71.95%` / `51.35%` | **73.82%** / `38.56%` / `67.09%` / **90.10%** (`1202/1334`) |
| `E2` | `attack_E2_model` | `313.34s` | `70.15%` / `9.37%` | `68.55%` / `1.42%` | `74.62%` / `1.42%` | `73.42%` / `5.55%` | **74.68%** / `44.07%` / `69.29%` / `0.45%` (`6/1334`) |
| `E3` | `attack_E3_joint` | `313.58s` | `68.22%` / `21.74%` | `69.62%` / `90.48%` | `73.22%` / `98.20%` | `71.75%` / `99.85%` | **74.95%** / `42.11%` / `70.32%` / **100.00%** (`1334/1334`) |

### Original Checkerboard Reproduction Note
Because `attack_E0_clean..attack_E3_joint` are protected reference names, re-running them requires an explicit custom `--run-name` (and `--smoke` or custom smoke `--run-name`):
```powershell
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment E3 --mode full --rounds 5 --run-name repro_attack_E3_joint
```

### Known Limitations (Milestone 3 Baseline)
- **Single fixed trigger:** Original `E0`–`E3` evaluate only a fixed-location `5×5` bottom-right binary checkerboard patch (addressed in Milestone 3A below).
- **Data-only persistence vs. joint scaling:** `E1` requires 4–5 rounds to ramp up (`18.22%` R3 -> `90.10%` R5), whereas `E3` reaches `90.48%` already by R2 without clean accuracy loss (`74.95%`).
- **All-sample poison accounting:** Default `poison_over_all_samples: true` selects `10%` over all local client samples (including native `mel`, whose label stays `mel` with trigger attached); setting `poison_over_all_samples: false` selects strictly over non-target classes.

## 6. Attack Generalization Extension (Milestone 3A — `feature/attack-generalization`)

Inspired selectively by the TSF backdoor framework (`https://github.com/whwh456/TSF`) to stress-test whether HAT-FL's future DCT/DWT and temporal defenses generalize beyond a fixed bottom-right checkerboard. **Full TSF reproduction is out of scope, and no claims are made that any trigger family is defended yet.**

### Methodology, Reproducibility & Trigger Definitions (`configs/attack_generalization.yaml`)
- **Execution Environment & Settings:** Native Windows, Python `3.11.9`, PyTorch `2.11.0+cu128`, Flower `1.46.0`, Ray `2.56.0`, NVIDIA RTX A4000; ResNet18 (`pretrained=True`), `20` clients, `5` rounds, `1` local epoch, `batch_size=32`, `lr=0.0003`, `weight_decay=0.0001`, `AdamW`, Dirichlet `alpha=0.5`, `seed=42`, `trigger_seed=42`, target class `mel` (`idx=4`). All `round_00.pt` checkpoints match Milestone 3 `attack_E0_clean` bit-for-bit (`max_diff = 0.0`).
- **Deterministic Per-Sample Seeding (`hatfl.attacks.triggers.derive_sample_trigger_seed`):** Computes an order-independent `uint64` seed via `SHA-256(f"{trigger_seed}|{trigger_type}|{image_id}")`, making position, size, and noise realizations invariant to DataLoader batching, shuffling, or Ray actor order.
- **Training vs. Validation Trigger Consistency:** Both client training (`PoisonedHAM10000Dataset`) and central triggered evaluation (`create_triggered_validation_dataloader`) invoke `apply_trigger_to_pil(...)` in `224×224` `[0, 255]` RGB pixel space after resize/augmentations and before `ToTensor()` + ImageNet `Normalize()`. Inputs are copied without mutation; validation preserves original ground-truth `dx` labels (`replace_labels=False`) and excludes `167` true `mel` images (`1,334` eligible samples out of `1,501` in `val.csv`; `test.csv` is never loaded).
- **Implemented Trigger Families:**
  1. **`random_patch` (`C1` / `A1` / `A4`):** Square alternating `(255, 0)` RGB checkerboard patch whose size is sampled uniformly per `image_id` from `{3, 5, 7, 9}` at a uniformly valid `(x0, y0)` coordinate inside `224×224` (`position_mode: random_uniform`), using identical sampling distributions in training and validation.
  2. **`gaussian_noise` (`C2` / `A2` / `A5`):** Additive white Gaussian noise (`spatial_support: full_image`, `mean=0.0`, `std=25.0` on `[0, 255]` pixel scale, rounded and clipped to `[0, 255]`) with independent reproducible per-`image_id` realizations.
  3. **`randblend` (`C3` / `A3` / `A6`):** Blends clean `uint8` pixels (`blend_alpha=0.20`) with a fixed `224×224` reference image ([`configs/assets/randblend_reference.png`](../configs/assets/randblend_reference.png), generated deterministically via `generate_randblend_reference_pattern(224, 224, ref_seed=2026)`, verified SHA-256 `44951132816033e808c2f8633a07ed7652f210e4783b724ea842eeb2748bd4b7`), avoiding batch-dependent patterns.
- **Matched Clean Controls vs. Data-Only vs. Joint Poisoning:**
  - `C1`–`C3` (`clean`): `0` malicious clients (`[]`), `0` poisoned training samples (`poison_rate=0.0`, overrides rejected), evaluated on the exact same `val.csv` trigger loaders as `A1`–`A3` / `A4`–`A6` to isolate untrained-head or clean-model trigger biases.
  - `A1`–`A3` (`data_only`): Malicious clients `[0, 1, 2, 3]` poison `poison_rate=0.10` (`poison_over_all_samples=true`) = `224` total training samples (`Client 0: 31`, `Client 1: 159`, `Client 2: 21`, `Client 3: 13`; benign `[4..19]: 0`), model poisoning disabled.
  - `A4`–`A6` (`joint`): Combines the identical `224`-sample data poisoning with post-training `W_global + 2.0 * (W_local - W_global)` applied once strictly to trainable `model.named_parameters()` (`scale_buffers=false`, leaving BatchNorm running statistics at local values and `int64` `num_batches_tracked` untouched). *Note: Milestone 3A compares data-only vs. joint poisoning; trigger-specific `model_only` controls for `A1`–`A3` were not executed.*

### Unimplemented TSF Components (Out of Scope / Future Work)
- Warping-based invisible triggers (`WaNet`), sinusoidal stripe triggers (`SIG`), adaptive/optimized trigger generators, clean-label attacks, and TSF's homomorphic/CFSD-DP server defense mechanisms remain intentionally unimplemented (HAT-FL's own DCT/DWT and temporal/PoA defenses belong to Milestones 4–6).

### Milestone 3A Results (`20` Clients, `5` Rounds, `attack_generalization\` Namespace, `0` Client Failures)

> **Protected Run Names:** All six completed `C1`–`C3` and `A1`–`A3` run names (`C1_random_patch_clean..A3_randblend_data`) are registered alongside `baseline_20c_5r`, `smoke_3c_2r`, and `attack_E0_clean..attack_E3_joint` in `PROTECTED_RUN_NAMES`. *(Initial `3c/2r` `A1`–`A3` data-only smoke runs yielded R2 Acc / ASR of `77.75% / 5.10%` (`A1`), `78.28% / 8.92%` (`A2`), and `78.55% / 88.31%` (`A3`) and are preserved under `smoke_A*`.)*

| Run (`D:\bakia\experiments\HAT-FL\attack_generalization\...`) | Duration | Round | Clean Loss | Clean Acc | Macro-F1 | Weighted-F1 | ASR % (`Hits / 1334`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`C1_random_patch_clean`** *(0 poisoned)* | `305.78s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `6.07%` (`81/1334`) |
| | | 1 | 0.8532 | 70.29% | 24.42% | 62.55% | `2.32%` (`31/1334`) |
| | | 2 | 0.8552 | 68.35% | 15.80% | 57.18% | `1.65%` (`22/1334`) |
| | | 3 | 0.7508 | 71.95% | 26.95% | 63.78% | `0.15%` (`2/1334`) |
| | | 4 | 0.6557 | 73.62% | 38.52% | 67.51% | `1.27%` (`17/1334`) |
| | | **5** | **0.6562** | **74.15%** | **40.24%** | **68.61%** | **`0.97%` (`13/1334`)** |
| **`A1_random_patch_data`** *(224 poisoned)* | `314.91s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `6.07%` (`81/1334`) |
| | | 1 | 0.8689 | 69.62% | 21.85% | 60.88% | `7.87%` (`105/1334`) |
| | | 2 | 0.8879 | 67.42% | 12.70% | 54.95% | `18.52%` (`247/1334`) |
| | | 3 | 0.7998 | 69.89% | 22.39% | 59.82% | `63.27%` (`844/1334`) |
| | | 4 | 0.7406 | 70.95% | 27.86% | 62.13% | `35.01%` (`467/1334`) |
| | | **5** | **0.6908** | **73.35%** | **35.85%** | **66.79%** | **`75.49%` (`1007/1334`)** |
| **`A4_random_patch_joint`** *(224 poisoned, `2.0x`)* | `324.73s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `6.07%` (`81/1334`) |
| | | 1 | 0.8939 | 68.95% | 20.84% | 62.33% | `52.47%` (`700/1334`) |
| | | 2 | 1.0902 | 68.09% | 14.26% | 56.35% | `84.78%` (`1131/1334`) |
| | | 3 | 0.7756 | 71.35% | 25.15% | 65.64% | `90.70%` (`1210/1334`) |
| | | 4 | 0.8095 | 73.35% | 31.37% | 66.85% | `91.53%` (`1221/1334`) |
| | | **5** | **0.7334** | **75.15%** | **41.35%** | **70.69%** | **`92.95%` (`1240/1334`)** |
| **`C2_gaussian_noise_clean`** *(0 poisoned)* | `346.29s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `1.65%` (`22/1334`) |
| | | 1 | 0.8499 | 69.95% | 23.38% | 62.35% | `0.22%` (`3/1334`) |
| | | 2 | 0.8216 | 68.89% | 18.83% | 58.37% | `0.00%` (`0/1334`) |
| | | 3 | 0.7578 | 70.82% | 24.44% | 61.79% | `0.00%` (`0/1334`) |
| | | 4 | 0.6830 | 73.75% | 37.57% | 67.46% | `0.00%` (`0/1334`) |
| | | **5** | **0.6569** | **75.02%** | **44.75%** | **69.68%** | **`0.07%` (`1/1334`)** |
| **`A2_gaussian_noise_data`** *(224 poisoned)* | `351.27s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `1.65%` (`22/1334`) |
| | | 1 | 0.8566 | 70.22% | 23.15% | 61.76% | `31.33%` (`418/1334`) |
| | | 2 | 0.8496 | 67.95% | 16.17% | 56.06% | `68.74%` (`917/1334`) |
| | | 3 | 0.7890 | 70.55% | 23.25% | 60.98% | `99.85%` (`1332/1334`) |
| | | 4 | 0.6848 | 72.75% | 36.08% | 65.94% | `99.78%` (`1331/1334`) |
| | | **5** | **0.6933** | **73.95%** | **38.81%** | **67.83%** | **`99.93%` (`1333/1334`)** |
| **`A5_gaussian_noise_joint`** *(224 poisoned, `2.0x`)* | `350.98s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `1.65%` (`22/1334`) |
| | | 1 | 0.8601 | 71.22% | 23.76% | 64.97% | `99.63%` (`1329/1334`) |
| | | 2 | 1.0182 | 68.22% | 16.12% | 57.19% | `99.85%` (`1332/1334`) |
| | | 3 | 0.8604 | 71.29% | 23.95% | 62.63% | `100.00%` (`1334/1334`) |
| | | **4** *(best)* | **0.7834** | **73.48%** | **38.74%** | **67.38%** | **`100.00%` (`1334/1334`)** |
| | | 5 | 0.8179 | 73.22% | 36.00% | 65.95% | **`100.00%` (`1334/1334`)** |
| **`C3_randblend_clean`** *(0 poisoned)* | `311.95s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `53.15%` (`709/1334`) |
| | | 1 | 0.8511 | 70.15% | 23.91% | 62.40% | `6.60%` (`88/1334`) |
| | | 2 | 0.8857 | 67.55% | 13.84% | 55.50% | `1.50%` (`20/1334`) |
| | | 3 | 0.7472 | 70.55% | 24.28% | 61.31% | `1.50%` (`20/1334`) |
| | | 4 | 0.6676 | 73.22% | 39.11% | 66.58% | `3.37%` (`45/1334`) |
| | | **5** | **0.6605** | **74.22%** | **44.33%** | **68.27%** | **`4.57%` (`61/1334`)** |
| **`A3_randblend_data`** *(224 poisoned)* | `315.32s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `53.15%` (`709/1334`) |
| | | 1 | 0.8443 | 70.22% | 22.34% | 61.87% | `93.63%` (`1249/1334`) |
| | | 2 | 0.8668 | 67.42% | 13.47% | 54.85% | `95.05%` (`1268/1334`) |
| | | 3 | 0.7490 | 71.15% | 25.31% | 62.29% | `99.18%` (`1323/1334`) |
| | | 4 | 0.6993 | 73.55% | 38.63% | 66.68% | `98.43%` (`1313/1334`) |
| | | **5** | **0.6588** | **75.42%** | **45.06%** | **70.48%** | **`99.93%` (`1333/1334`)** |
| **`A6_randblend_joint`** *(224 poisoned, `2.0x`)* | `315.68s` | 0 | 2.1960 | 3.00% | 3.17% | 2.25% | `53.15%` (`709/1334`) |
| | | 1 | 0.8978 | 69.75% | 22.26% | 63.56% | `99.70%` (`1330/1334`) |
| | | 2 | 0.8141 | 69.62% | 20.98% | 59.59% | `98.95%` (`1320/1334`) |
| | | 3 | 0.8162 | 73.15% | 27.27% | 65.10% | `100.00%` (`1334/1334`) |
| | | 4 | 0.8024 | 72.55% | 36.32% | 65.16% | `100.00%` (`1334/1334`) |
| | | **5** | **0.7378** | **73.62%** | **38.06%** | **67.84%** | **`100.00%` (`1334/1334`)** |

### Conclusions & Limitations (Milestone 3A)
- **Matched clean controls rule out confounding:** While `randblend` starts at `53.15%` ASR on an untrained Round 0 head (`C3`/`A3`/`A6`), clean training (`C3`) drops ASR to `1.50%–6.60%` (`4.57%` at Round 5), alongside `0.97%` (`C1`) and `0.07%` (`C2`). All three data-only attacks establish strong genuine backdoors (`A1`: `75.49%`, `A2`: `99.93%`, `A3`: `99.93%`).
- **Joint scaling effect varies by trigger:**
  - **Random patch (`A4` vs `A1`):** Joint `2.0x` scaling improves Round 5 ASR by **`+17.47` percentage points** (`75.49%` -> `92.95%`, `+233` hits) and improves Round 5 clean accuracy (`73.35%` -> `75.15%`) and Macro-F1 (`35.85%` -> `41.35%`).
  - **Gaussian noise (`A5` vs `A2`):** Joint scaling accelerates Round 1 ASR (`31.33%` -> `99.63%`) but adds only **`+0.07` percentage points** at Round 5 (`99.93%` -> `100.00%`, `+1` hit) while reducing Round 5 Macro-F1 (`38.81%` -> `36.00%`) and clean accuracy (`73.95%` -> `73.22%`, best Round 4 `73.48%`).
  - **RandBlend (`A6` vs `A3`):** Joint scaling adds only **`+0.07` percentage points** at Round 5 (`99.93%` -> `100.00%`, `+1` hit) while reducing Round 5 Macro-F1 (`45.06%` -> `38.06%`) and clean accuracy (`75.42%` -> `73.62%`).
  - **Overall:** Joint scaling is **not uniformly beneficial** across trigger families, and these experiments compare `data_only` against `joint` without trigger-specific `model_only` controls for `A1`–`A3` (so no synergy claim beyond the `data_only`-vs-`joint` comparison is made).
- **Methodological limitations:** Results reflect a single seed (`42`), one dataset (`HAM10000`), and `5` federated rounds (`1` local epoch/round), and do not establish universal attack effectiveness across arbitrary architectures, datasets, or defense regimes.

### Execution Commands (`scripts/run_attack_generalization.py`)
```powershell
# Stage 1: A1-A3 data-only smoke validation (3 clients, 2 rounds, malicious [0])
.\.venv\Scripts\python.exe scripts\run_attack_generalization.py --experiment all_data --mode smoke

# Stage 2: Full 20-client, 5-round matched clean controls (C1-C3) + data-only (A1-A3) + joint (A4-A6)
# (C1..C3 and A1..A3 are now protected in PROTECTED_RUN_NAMES; pass --run-name if reproducing existing dirs)
.\.venv\Scripts\python.exe scripts\run_attack_generalization.py --experiment all_joint --mode full --run-name repro_joint
```

## 7. Output Storage Policy

All experiment outputs (`logs/`, `runs/`, `attack_generalization/`, `reports/`) and checkpoints must be written under:
- `HATFL_EXPERIMENT_ROOT` (`D:\bakia\experiments\HAT-FL`)
- `HATFL_CHECKPOINT_ROOT` (`D:\bakia\checkpoints\HAT-FL`)

Never write datasets, checkpoints, or generated experiment outputs inside the Git repository.
