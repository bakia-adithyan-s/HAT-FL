# HAM10000 Dataset Documentation

> **Status:** Foundation configured; `scripts/prepare_dataset.py` preserved for lesion-level split generation.

## 1. Storage Location (External to Git)

- Root directory: `D:\bakia\datasets\HAM10000` (configured via `HATFL_DATA_ROOT`)
- Expected contents:
  - `extracted/` — Extracted `.jpg` lesion images (`<image_id>.jpg`)
  - `HAM10000_metadata` — Metadata CSV file (no `.csv` extension in local store) containing `image_id`, `lesion_id`, `dx`, etc.
  - `splits/` — Generated lesion-isolated `train.csv`, `val.csv`, `test.csv` manifests produced by `scripts/prepare_dataset.py`

## 2. Lesion-Level Isolation Policy

HAM10000 contains multiple images per `lesion_id`. To prevent data leakage across splits:
- Splits are generated using `StratifiedGroupKFold` grouped by `lesion_id` and stratified by `dx`.
- Zero `lesion_id` overlap is verified across train, validation, and test manifests.

## 3. Planned Federated Partitioning (Milestone 1)

- Non-IID Dirichlet partitioning (`alpha` configurable in `configs/dataset.yaml`) across `num_clients = 20` simulated clients.
- Client partitioning must preserve `lesion_id` grouping or strictly operate on the training split so test/validation sets remain isolated.
