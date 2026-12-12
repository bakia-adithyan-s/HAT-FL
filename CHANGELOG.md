# Changelog

All notable changes to the HAT-FL project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — Milestone 1 (`feature/dataset-preparation`, target tag `v0.2-ham10000`)

> **Status:** Dataset pipeline implemented and dry-run validated on `feature/dataset-preparation`; existing external `splits/{train,val,test}.csv` remain preserved untouched pending explicit approval to overwrite.

### Added
- `src/hatfl/data/preprocessing.py`: metadata validation, `StratifiedGroupKFold(n_splits=20)` 14/3/3 (`70/15/15`) lesion-grouped splitting, invariant validation, split summaries, and safe overwrite-guarded `save_splits()`.
- `src/hatfl/data/transforms.py`: `224×224` ImageNet-normalized training augmentations and deterministic evaluation transforms.
- `src/hatfl/data/ham10000.py`: `HAM10000Dataset`, 7-class label mapping, `ProjectPaths`-based image resolution, and DataLoader helpers.
- `src/hatfl/data/partitioner.py`: lesion-grouped non-IID Dirichlet federated partitioner (`num_clients=20`, `alpha=0.5`, `min_samples_per_client=10`) with strict lesion isolation.
- `scripts/inspect_dataset.py`: read-only inspection CLI for metadata, splits, and Dirichlet client distributions.
- `tests/test_dataset.py` and `tests/test_partitioner.py`: synthetic unit and end-to-end integration tests.

### Changed
- `scripts/prepare_dataset.py`: refactored to use `hatfl.data.preprocessing`, `ProjectPaths`, `configs/dataset.yaml`, and a safe dry-run default (`--write --force` required to replace existing CSVs).
- `configs/dataset.yaml`: configured `n_splits: 20` (`14/3/3` folds) and validation tolerances (`0.02`).
- `IMPLEMENTATION_ROADMAP.md` and `docs/deliverables.md`: updated Milestone 1 tag to `v0.2-ham10000` and shifted subsequent milestone tags (`v0.3-fl-baseline` through `v0.9-final-evaluation`).

---

## [0.1.0] — Milestone 0 (`v0.1-foundation`)

### Added
- Project documentation: `README.md`, `IMPLEMENTATION_ROADMAP.md`, `CHANGELOG.md`, and `docs/` (`architecture.md`, `dataset_documentation.md`, `experiments.md`, `deliverables.md`).
- Packaging and dependency files: `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`, and `.env.example`.
- Package directory structure under `src/hatfl/` with `__init__.py` files for `data`, `models`, `federated`, `attacks`, `defenses`, `defenses/data`, `defenses/model`, `security`, `evaluation`, and `utils`.
- Foundation utilities in `src/hatfl/utils/`:
  - `paths.py`: centralized `pathlib.Path` configuration for project root and external dataset/experiment/checkpoint directories with `.env` support.
  - `config.py`: YAML configuration loader and validator.
  - `logging.py`: structured console/file logger setup.
  - `reproducibility.py`: deterministic seed configuration helper.
- Initial YAML configurations in `configs/` (`dataset.yaml`, `model.yaml`, `federated.yaml`, `attacks.yaml`, `data_defense.yaml`, `model_defense.yaml`, `blockchain.yaml`, `evaluation.yaml`).
- Environment verification script (`scripts/verify_environment.py`) and foundation test suite (`tests/test_environment.py`, `tests/test_paths_and_config.py`).

### Preserved
- Existing working files preserved without modification: `scripts/prepare_dataset.py` and local `.env`.
- Updated `PROJECT_CONTEXT.md` to record confirmed Windows environment versions and the passed Flower 3-client, 2-round simulation test.

### Review Corrections (on `feature/project-foundation`)
- Aligned Milestone 0 target tag (`v0.1-foundation`), deliverable branch (`deliverables/00-foundation`), and `feature branch → main → immutable deliverable branch + annotated tag` workflow across roadmap and docs without creating release branches or tags yet.
- Clarified distinct roles of `pyproject.toml`, `requirements.txt` (with PyTorch cu128 wheel index), and `requirements-lock.txt`, plus installation reproduction steps.
- Enhanced `scripts/verify_environment.py` and `tests/` to clearly separate required dependencies, optional CUDA availability, package imports, external paths, and YAML configs.
- Documented the known `scripts/prepare_dataset.py` split-ratio discrepancy (~89.41% / 5.59% / 5.00% vs intended ~70% / 15% / 15%) as pending Milestone 1 work.
