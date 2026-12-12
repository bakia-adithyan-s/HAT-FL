# HAT-FL Implementation Roadmap

This roadmap tracks each milestone, its feature branch, its immutable deliverable snapshot, and its current status.

| Milestone | Feature Branch | Deliverable Branch | Tag | Status |
|---|---|---|---|---|
| 0. Project Foundation | `feature/project-foundation` | `deliverables/00-foundation` | `v0.1-foundation` | **Complete** |
| 1. HAM10000 Dataset Preparation | `feature/dataset-preparation` | `deliverables/01-ham10000` | `v0.2-ham10000` | **In Progress** (implemented & dry-run validated; awaiting approval to write split CSVs) |
| 2. Flower FL Baseline | `feature/flower-baseline` | `deliverables/02-fl-baseline` | `v0.3-fl-baseline` | Pending |
| 3. Joint Backdoor Attacks | `feature/backdoor-attacks` | `deliverables/03-backdoor-attacks` | `v0.4-backdoor-attacks` | Pending |
| 4. Adaptive DCT/DWT Data Defense | `feature/dct-dwt-defense` | `deliverables/04-data-defense` | `v0.5-data-defense` | Pending |
| 5. Heterogeneity & Temporal Model Defense | `feature/model-defense` | `deliverables/05-model-defense` | `v0.6-model-defense` | Pending |
| 6. Blockchain Integrity & PoA Security | `feature/blockchain-security` | `deliverables/06-blockchain` | `v0.7-blockchain` | Pending |
| 7. Integrated HAT-FL Pipeline | `feature/hatfl-integration` | `deliverables/07-integrated-hatfl` | `v0.8-integrated-hatfl` | Pending |
| 8. Final Evaluation & Ablations | `feature/final-evaluation` | `deliverables/08-final-evaluation` | `v0.9-final-evaluation` | Pending |

---

## Milestone Scope Details

### Milestone 0 — Project Foundation (`feature/project-foundation`) — Complete
- Repository layout (`configs/`, `src/hatfl/`, `scripts/`, `tests/`, `notebooks/`, `docs/`)
- Package initialization (`__init__.py`) and packaging metadata (`pyproject.toml`, `requirements.txt`, `requirements-lock.txt`)
- Centralized `pathlib.Path` path resolution (`src/hatfl/utils/paths.py`) and YAML config loading (`src/hatfl/utils/config.py`)
- Logging and reproducibility utilities (`src/hatfl/utils/logging.py`, `src/hatfl/utils/reproducibility.py`)
- Initial YAML configuration schemas in `configs/`
- Environment verification script and foundation unit tests
- *Release status:* Implemented and verified on `feature/project-foundation`; merge into `main`, `deliverables/00-foundation`, and tag `v0.1-foundation` will be created after review.

### Milestone 1 — Dataset Preparation (`feature/dataset-preparation`) — In Progress
- Implemented `hatfl.data` (`preprocessing.py`, `transforms.py`, `ham10000.py`, `partitioner.py`)
- Updated `scripts/prepare_dataset.py` to generate ~70% / ~15% / ~15% lesion-grouped splits (`StratifiedGroupKFold(n_splits=20)` with 14 / 3 / 3 folds) with a safe dry-run default (`--write --force` required to replace existing CSVs)
- Added read-only `scripts/inspect_dataset.py` and synthetic dataset/partitioner unit & integration tests (`tests/test_dataset.py`, `tests/test_partitioner.py`)
- *Pending approval:* Explicit user confirmation to replace `D:\bakia\datasets\HAM10000\splits\{train,val,test}.csv` before release `v0.2-ham10000`.

### Milestone 2 — Flower FL Baseline (`feature/flower-baseline`)
- ResNet18 backbone (`hatfl.models.resnet`, `hatfl.models.model_utils`)
- Flower ClientApp, ServerApp, FedAvg strategy, simulation runner (`hatfl.federated`)
- Baseline training script (`scripts/run_baseline.py`) and federated tests

### Milestone 3 — Joint Backdoor Attacks (`feature/backdoor-attacks`)
- Trigger generators, data poisoning (pre-training), model poisoning (post-training scaling/replacement)
- Attack scripts and verification tests (`hatfl.attacks`, `tests/test_attacks.py`)

### Milestone 4 — Adaptive Multi-Resolution Data Defense (`feature/dct-dwt-defense`)
- DCT, DWT, and adaptive frequency filtering (`hatfl.defenses.data`)

### Milestone 5 — Heterogeneity-Aware & Temporal Model Defense (`feature/model-defense`)
- Update feature extraction, heterogeneity normalization, temporal anomaly detection, robust scoring, robust aggregation (`hatfl.defenses.model`)

### Milestone 6 — Blockchain Update Integrity (`feature/blockchain-security`)
- Cryptographic hashing, digital signatures, Merkle trees, Proof-of-Authority ledger verification (`hatfl.security`)

### Milestone 7 — Integrated HAT-FL (`feature/hatfl-integration`)
- End-to-end orchestration combining data defense, model defense, and PoA integrity verification

### Milestone 8 — Final Evaluation & Ablations (`feature/final-evaluation`)
- Clean accuracy, attack success rate (ASR), detection metrics, runtime/communication overhead, ablation studies, and result visualization notebooks
