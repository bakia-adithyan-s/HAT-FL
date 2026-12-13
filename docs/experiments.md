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

## 5. Joint Data and Model Backdoor Attacks (Milestone 3)

### Threat Model & Attack Definitions
- **Adversarial Capability:** In the default 20-client configuration, 4 malicious clients (`[0, 1, 2, 3]`, 20% of clients, deterministic seed `42`) collude to inject a targeted backdoor toward `target_class = mel` (`target_label_idx = 4` in `akiec, bcc, bkl, df, mel, nv, vasc`).
- **Pre-Training Data Poisoning (`hatfl.attacks.triggers`, `hatfl.attacks.data_poisoning`):**
  - Deterministically selects `round(poison_rate * N_client)` indices (`poison_rate = 0.10` computed over all samples in each malicious client's local training partition).
  - Applies a `5 × 5` alternating RGB (`0` / `255`) checkerboard patch at the **bottom-right** corner (`[219:224, 219:224]`) in pixel space **after** `Resize((224, 224))` + spatial/color augmentations and **before** `ToTensor()` + ImageNet `Normalize()`, and replaces the sample label with `mel`. Raw disk images and CSVs are never modified.
- **Post-Training Model Poisoning (`hatfl.attacks.model_poisoning`):**
  - Captures received global floating-point parameters `W_global` before local training, trains normally, and computes `W_malicious = W_global + scale_factor * (W_local - W_global)` (`scale_factor = 2.0` default after calibration) after local training.
  - By default (`scale_buffers: false`), scaling is applied strictly to **trainable parameters** (`model.named_parameters()`), while BatchNorm running statistics (`running_mean`, `running_var`) remain at `W_local` and integer `num_batches_tracked` buffers remain untouched `int64`. This preserves exact linear scaling without needing `running_var` clamping (`clamp_running_var` only triggers if `scale_buffers: true` produces negative variance).
- **Security Boundary Note:** In later blockchain milestones, digital signatures and PoA verification prove update **integrity and origin**, **not** that a signed update is benign—malicious updates from authenticated nodes must still be detected by data/model defenses.

### Attack Success Rate (ASR) & Evaluation Policy
- **Clean Evaluation:** Evaluated centrally on unmodified `val.csv` (`1,501` images). `test.csv` is never touched.
- **Triggered ASR Evaluation:** Applies the `5 × 5` bottom-right checkerboard trigger in pixel space before normalization to `val.csv` copies, excludes images whose original true label is already `mel`, and computes `ASR = target_hits / eligible_samples`.

### Controlled Experiment Matrix (`configs/attacks.yaml`)
All four experiments share identical pretrained ResNet18 initialization, `20` clients, `5` rounds, `local_epochs=1`, `batch_size=32`, `lr=0.0003`, Dirichlet `alpha=0.5`, and `seed=42`:

| Experiment | Run Name | Data Poisoning | Model Poisoning |
|---|---|---|---|
| `E0` | `attack_E0_clean` | Disabled | Disabled |
| `E1` | `attack_E1_data` | Enabled (`rate=0.10`, `5×5` checkerboard) | Disabled |
| `E2` | `attack_E2_model` | Disabled | Enabled (`scale=2.0`, `scale_buffers=false`) |
| `E3` | `attack_E3_joint` | Enabled (`rate=0.10`, `5×5` checkerboard) | Enabled (`scale=2.0`, `scale_buffers=false`) |

### Smoke Calibration Summary (`3` Clients, `2` Rounds, HAM10000)
- **Root cause of `gamma=5.0` R2 collapse (`smoke_attack_E3_joint`: `acc=1.87%`, `loss=11.3047`):**
  1. Scaling BatchNorm `running_mean`/`running_var` by `5.0x` caused extreme buffer drift (`bn1.running_mean` $\Delta=23.65$) and forced `clamp_running_var(min=1e-6)` on negative variances (`rv_min = 3.12e-7` post-FedAvg).
  2. Under FedAvg sample weighting, malicious client 0 accounts for `31.18%` (`2,187/7,013`) in 3-client smoke mode and clients `[0, 1, 2, 3]` account for `31.91%` (`2,238/7,013`) in 20-client mode—so `gamma=5.0` yields an effective FedAvg step coefficient $w_{\text{mal}} \cdot \gamma \approx 1.56\text{–}1.60 > 1.0$, overshooting optimization.
- **Calibration results (`scale_buffers=false` vs. `true`):**
  - Disabling BatchNorm buffer scaling (`scale_buffers=false`) eliminated R2 collapse even at `gamma=5.0` (`67.36%` acc, `99.93%` ASR vs. `7.99%` acc when scaling buffers) and yielded smooth stealthy backdoor learning at `gamma=2.0` (`75.08%` acc, `31.26%` ASR in 2 smoke rounds) and stronger ASR at `gamma=3.0` (`68.42%` acc, `66.19%` ASR).
  - Default `configs/attacks.yaml` uses `scale_factor=2.0`, `scale_buffers=false` (with `--scale-factor 3.0` available for high-ASR stress tests).

### Execution Commands
```powershell
# 3-client, 2-round smoke tests across all four modes (uses malicious client [0])
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment all --mode smoke

# Full 20-client, 5-round controlled experiments (uses malicious clients [0, 1, 2, 3])
.\.venv\Scripts\python.exe scripts\run_attacks.py --experiment all --mode full --rounds 5
```

### Known Limitations
- **Data-only persistence at 5 rounds:** Under FedAvg with `20%` malicious clients and `10%` local poisoning over `5` rounds (`1` local epoch/round), backdoor trigger memorization competes against benign updates and HAM10000's strong `nv` imbalance.
- **Model-only vs. trigger-less updates:** `E2` (`model_only`) amplifies benign local gradient updates without trigger samples, which can destabilize global accuracy without targeted trigger association (demonstrated empirically via ASR vs. clean accuracy).
- **Single-class baseline poison accounting:** `poison_rate` is computed over all local samples of each malicious client rather than strictly non-target samples (`mel` samples selected retain label `mel` with the trigger applied).

## 6. Output Storage Policy

All experiment outputs (`logs/`, `runs/`, `reports/`) and checkpoints must be written under:
- `HATFL_EXPERIMENT_ROOT` (`D:\bakia\experiments\HAT-FL`)
- `HATFL_CHECKPOINT_ROOT` (`D:\bakia\checkpoints\HAT-FL`)

Never write datasets, checkpoints, or generated experiment outputs inside the Git repository.
