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

## 4. Output Storage Policy

All experiment outputs (`logs/`, `runs/`, `reports/`) and checkpoints must be written under:
- `HATFL_EXPERIMENT_ROOT` (`D:\bakia\experiments\HAT-FL`)
- `HATFL_CHECKPOINT_ROOT` (`D:\bakia\checkpoints\HAT-FL`)

Never write datasets, checkpoints, or generated experiment outputs inside the Git repository.
