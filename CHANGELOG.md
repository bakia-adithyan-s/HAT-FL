# Changelog

All notable changes to the HAT-FL project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — Milestone 0 (`feature/project-foundation`, target tag `v0.1-foundation`)

> **Release Status:** Foundation implementation and local verification are complete on `feature/project-foundation`. Review, merge into `main`, creation of `deliverables/00-foundation`, and annotated tag `v0.1-foundation` have **not yet been executed**.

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
