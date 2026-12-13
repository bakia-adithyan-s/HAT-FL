# Changelog

All notable changes to the HAT-FL project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — Milestone 3 (`feature/backdoor-attacks`, target tag `v0.4-backdoor-attacks`)

> **Status:** Milestone 3 backdoor attack framework in progress on `feature/backdoor-attacks`; release snapshot `deliverables/03-backdoor-attacks` and tag `v0.4-backdoor-attacks` not yet created.

### Added
- `src/hatfl/attacks/triggers.py`: non-mutating pixel-space `5×5` bottom-right checkerboard trigger generation and coordinate helpers.
- `src/hatfl/attacks/data_poisoning.py`: deterministic sample index selection (`poison_rate=0.10`), pre-normalization trigger injection, and `PoisonedHAM10000Dataset`.
- `src/hatfl/attacks/model_poisoning.py`: post-training `W_global + scale_factor * (W_local - W_global)` scaling (`scale_factor=2.0`, `scale_buffers=false` default) preserving key ordering, excluding integer `num_batches_tracked`, keeping BatchNorm running statistics unscaled by default, and providing optional `running_var` clamping only when `scale_buffers=true`.
- `src/hatfl/attacks/attack_config.py`: strict configuration validation and deterministic malicious client selection across `E0..E3` modes (`clean`, `data_only`, `model_only`, `joint`).
- `src/hatfl/attacks/evaluation.py`: non-target-only triggered validation DataLoader and Attack Success Rate (ASR) evaluation.
- `scripts/run_attacks.py`: controlled experiment runner for `E0..E3` in `smoke` and `full` modes (with `--no-scale-buffers` and `--scale-factor` calibration flags).
- `tests/test_attacks.py`: unit and synthetic Flower/Ray simulation tests for triggers, data poisoning, model scaling, BatchNorm buffer handling, ASR, benign equivalence, and all attack modes.

### Changed
- `configs/attacks.yaml`: configured clean defaults (`enabled: false`, `mode: clean`) alongside calibrated Milestone 3 attack parameters (`5×5` bottom-right checkerboard, `target_class: mel`, `poison_rate: 0.10`, `scale_factor: 2.0`, `scale_buffers: false`, `malicious_client_ids: [0, 1, 2, 3]`).
- `src/hatfl/federated/`: integrated optional `AttackConfig` client hooks (`client_app.py`), server-side triggered ASR evaluation (`strategy.py`), and `run_attack_experiment()` (`simulation.py`) while preserving unmodified clean baseline behavior.
- `README.md`, `IMPLEMENTATION_ROADMAP.md`, `docs/deliverables.md`, and `docs/experiments.md`: updated Milestone 2 as complete/released (`v0.3-fl-baseline`, `c52849f`), marked Milestone 3 in progress (`v0.4-backdoor-attacks`), and documented the threat model, experiment matrix, and ASR definitions.

---

## [0.3.0] — Milestone 2 (`v0.3-fl-baseline`, commit `c52849f`)

> **Status:** Completed and merged into `main` (`baseline_20c_5r`: 75.15% val accuracy, 48.28% Macro-F1, 69.83% Weighted-F1).

### Added
- `src/hatfl/models/resnet.py` and `src/hatfl/models/model_utils.py`: ResNet18 7-class classifier, CPU/GPU selection, float-state FedAvg parameter serialization (preserving BatchNorm `running_mean`/`running_var` while excluding integer `num_batches_tracked`), and local train/eval loops.
- `src/hatfl/evaluation/clean_accuracy.py`: server-side multi-class validation metrics (`loss`, `accuracy`, macro/weighted P/R/F1, per-class metrics, `7×7` confusion matrix in `akiec..vasc` order).
- `src/hatfl/utils/checkpoint.py`: checkpoint save/load utilities writing to `HATFL_CHECKPOINT_ROOT`.
- `src/hatfl/federated/`: Flower `ClientApp`, `ServerApp`, `FedAvg` strategy (`fraction_evaluate=0.0`), and Ray simulation orchestration saving artifacts to `HATFL_EXPERIMENT_ROOT`.
- `scripts/run_baseline.py`: CLI supporting `--mode smoke` and `--mode full`.
- `tests/test_models.py`, `tests/test_evaluation.py`, and `tests/test_federated.py`.
- Validated HAM10000 3-client/2-round smoke test (`0` failures) and 20-client/5-round baseline (`75.15%` validation accuracy, `48.28%` Macro-F1, `69.83%` Weighted-F1 at round 5 best checkpoint; class-imbalance limitation documented).

### Changed
- `configs/federated.yaml`: set `fraction_evaluate: 0.0`, `min_evaluate_clients: 0`, `client_num_workers: 0`, and `full_rounds: 5`.
- `README.md`, `IMPLEMENTATION_ROADMAP.md`, `docs/deliverables.md`, and `docs/experiments.md`: updated Milestone 0 (`v0.1-foundation`) and Milestone 1 (`v0.2-ham10000`) as complete/released, marked Milestone 2 implementation complete pending `v0.3-fl-baseline`, and documented baseline results and class-imbalance limitations.

---

## [0.2.0] — Milestone 1 (`v0.2-ham10000`)

> **Status:** Completed and merged; HAM10000 70/15/15 lesion-grouped split manifests generated and verified (`7013 / 1501 / 1501`).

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
