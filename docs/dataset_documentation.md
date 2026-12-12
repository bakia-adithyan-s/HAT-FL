# HAM10000 Dataset Documentation

> **Status:** Milestone 1 (`feature/dataset-preparation`) pipeline implemented and dry-run validated; existing split CSVs preserved pending explicit approval to write updated `70/15/15` manifests.

## 1. Storage Location (External to Git)

- Root directory: `D:\bakia\datasets\HAM10000` (configured via `HATFL_DATA_ROOT` in `src/hatfl/utils/paths.py`)
- Contents:
  - `extracted/` — `10,015` extracted `.jpg` lesion images (`<image_id>.jpg`)
  - `HAM10000_metadata` — Metadata CSV (`10,015` records, `7,470` unique `lesion_id`s, `7` `dx` classes)
  - `splits/` — `train.csv`, `val.csv`, `test.csv` manifests

## 2. Lesion-Level Isolation & 70/15/15 Splitting (`hatfl.data.preprocessing`)

HAM10000 contains **10,015 images** across **7,470 unique lesions** (`1`–`6` images per lesion, `0` lesions with conflicting `dx` labels). To prevent data leakage while matching global class proportions:
- `create_lesion_grouped_splits()` uses `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` stratified on image-level `dx` and grouped by `lesion_id`.
- Folds are allocated **14 / 3 / 3** (`70%` train / `15%` validation / `15%` test).
- Every run validates: zero `lesion_id` overlap across splits, zero duplicate `image_id`s, all image files present, and split/class proportions within configured tolerances (`configs/dataset.yaml`).
- **Safe dry-run workflow:** `scripts/prepare_dataset.py` runs in read-only dry-run mode by default; writing or overwriting `splits/*.csv` requires explicit `--write` (and `--force` if files exist).

## 3. PyTorch Dataset, Transforms & Federated Partitioning

- **Dataset & Transforms (`hatfl.data.ham10000`, `hatfl.data.transforms`):** `HAM10000Dataset` resolves image paths dynamically via `ProjectPaths.dataset_images_dir`, maps the 7 classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) deterministically, and applies `224×224` ImageNet-normalized transforms (stochastic augmentations for `train`, deterministic resize/normalize for `val`/`test`).
- **Federated Partitioning (`hatfl.data.partitioner`):** `partition_dirichlet_lesion_grouped()` partitions `train` lesions across `20` clients using Dirichlet sampling (`alpha=0.5`, `seed=42`, `min_samples_per_client=10`). Every `lesion_id` is assigned atomically to a single client, with targeted majority-class whole-lesion repair only if a client falls below `min_samples_per_client`.
- **Read-Only Inspection:** Run `.\.venv\Scripts\python.exe scripts\inspect_dataset.py` to inspect metadata, dry-run splits, and Dirichlet partition statistics.
