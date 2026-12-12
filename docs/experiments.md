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

## 5. Output Storage Policy

All experiment outputs (`logs/`, `runs/`, `reports/`) and checkpoints must be written under:
- `HATFL_EXPERIMENT_ROOT` (`D:\bakia\experiments\HAT-FL`)
- `HATFL_CHECKPOINT_ROOT` (`D:\bakia\checkpoints\HAT-FL`)

Never write datasets, checkpoints, or generated experiment outputs inside the Git repository.
