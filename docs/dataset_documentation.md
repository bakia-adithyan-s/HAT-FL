# HAM10000 Dataset Documentation

> **Status:** Foundation configured; `scripts/prepare_dataset.py` preserved for lesion-level split generation.

## 1. Storage Location (External to Git)

- Root directory: `D:\bakia\datasets\HAM10000` (configured via `HATFL_DATA_ROOT`)
- Expected contents:
  - `extracted/` — Extracted `.jpg` lesion images (`<image_id>.jpg`)
  - `HAM10000_metadata` — Metadata CSV file (no `.csv` extension in local store) containing `image_id`, `lesion_id`, `dx`, etc.
  - `splits/` — Generated lesion-isolated `train.csv`, `val.csv`, `test.csv` manifests produced by `scripts/prepare_dataset.py`

## 2. Lesion-Level Isolation Policy & Known Milestone 1 Split Issue

HAM10000 contains **10,015 images** across **7,470 unique lesions** (`lesion_id`). To prevent data leakage across splits:
- Splits must preserve strict `lesion_id` isolation (zero `lesion_id` overlap across train, validation, and test manifests) and stratify by `dx`.
- **Known Split Ratio Discrepancy (Pending Milestone 1 on `feature/dataset-preparation`):**
  - The preserved `scripts/prepare_dataset.py` currently uses nested `StratifiedGroupKFold(n_splits=20)` and `StratifiedGroupKFold(n_splits=17)` calls, which yield approximately **89.41% train / 5.59% validation / 5.00% test** rather than the intended **~70% train / ~15% validation / ~15% test** split.
  - Per Milestone 0 policy, `scripts/prepare_dataset.py` and existing split CSVs are preserved untouched in Milestone 0; correcting the split generation to ~70/15/15 with lesion-level isolation is a required deliverable in **Milestone 1 (`feature/dataset-preparation`)**.

## 3. Planned Federated Partitioning (Milestone 1)

- Non-IID Dirichlet partitioning (`alpha` configurable in `configs/dataset.yaml`) across `num_clients = 20` simulated clients.
- Client partitioning must preserve `lesion_id` grouping or strictly operate on the training split so test/validation sets remain isolated.
