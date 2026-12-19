# Dataset Documentation — Active Benchmark: MNIST

> **Status:** Active benchmark is **MNIST** (`D:\bakia\datasets\MNIST`). A future multi-hospital medical dataset will be integrated later (do not assume its schema, class count, or file format yet). Historical external artifacts from earlier iterations are not modified by active scripts.

## 1. MNIST Storage Layout (External to Git)

- Root: `D:\bakia\datasets\MNIST` (`HATFL_MNIST_ROOT` in `src/hatfl/utils/paths.py`)
- `MNIST/raw/` — Official TorchVision IDX binaries (`60,000` train + `10,000` test, read-only)
- `processed/` — `train_images.npy`, `train_labels.npy`, `official_test_images.npy`, `official_test_labels.npy`
- `splits/` — Stratified `70/15/15` development split (`train.csv` `42,000`, `val.csv` `9,000`, `internal_test.csv` `9,000`) plus strictly isolated `official_test.csv` (`10,000`)
- `clients/` — `client_00.csv`..`client_19.csv` and `partition_summary.json` (sample-level Dirichlet `alpha=0.5`, `seed=42`, `min_samples_per_client=10`)

## 2. Class Counts & Non-IID Partitioning

- Actual official train class counts (`60,000`): `0:5923, 1:6742, 2:5958, 3:6131, 4:5842, 5:5421, 6:5918, 7:6265, 8:5851, 9:5949`.
- Actual official test class counts (`10,000`, isolated): `0:980, 1:1135, 2:1032, 3:1010, 4:982, 5:892, 6:958, 7:1028, 8:974, 9:1009`.
- `20`-client partition (`42,000` train): `min=942`, `max=4,852`, `mean=2,100.0`, `std=950.8`; malicious clients `[0..3]` hold `7,967 / 42,000` (`18.97%`).
- `official_test.csv` and `official_test_images.npy` are never loaded during training, validation, attack calibration, or model selection.

## 3. Verification Commands

```powershell
.\.venv\Scripts\python.exe scripts\prepare_mnist.py      # read-only dry-run
.\.venv\Scripts\python.exe scripts\inspect_mnist.py      # read-only manifest & partition verification
```
