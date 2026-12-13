# Deliverables & Git Branching Strategy

HAT-FL uses a **feature branch → `main` → immutable deliverable branch + annotated tag** workflow so every completed milestone can be inspected or recovered independently.

Current active development branch: `feature/attack-generalization` (Milestone 3A controlled attack generalization implementation & experiments complete, pending review and proposed release `deliverables/03a-attack-generalization` / `v0.4a-attack-generalization` — not yet created). Milestones 0 (`v0.1-foundation`, `deliverables/00-foundation`), 1 (`v0.2-ham10000`, `deliverables/01-ham10000`), 2 (`v0.3-fl-baseline`, `deliverables/02-fl-baseline`, commit `c52849f`), and 3 (`v0.4-backdoor-attacks`, `deliverables/03-backdoor-attacks`, commit `9ff4e71`) are complete and released. Future deliverable snapshots (`deliverables/*`) and annotated release tags are created **only after** reviewing and merging a completed feature branch into `main`.

## 1. Branch & Snapshot Mapping

| Milestone | Feature Branch | Immutable Deliverable Branch | Tag |
|---|---|---|---|
| 0. Project Foundation | `feature/project-foundation` | `deliverables/00-foundation` | `v0.1-foundation` |
| 1. Dataset Preparation | `feature/dataset-preparation` | `deliverables/01-ham10000` | `v0.2-ham10000` |
| 2. Flower FL Baseline | `feature/flower-baseline` | `deliverables/02-fl-baseline` | `v0.3-fl-baseline` |
| 3. Joint Backdoor Attacks | `feature/backdoor-attacks` | `deliverables/03-backdoor-attacks` | `v0.4-backdoor-attacks` |
| 3A. Attack Generalization *(proposed)* | `feature/attack-generalization` | `deliverables/03a-attack-generalization` *(planned)* | `v0.4a-attack-generalization` *(planned)* |
| 4. Adaptive DCT/DWT Defense | `feature/dct-dwt-defense` | `deliverables/04-data-defense` | `v0.5-data-defense` |
| 5. Model Defense | `feature/model-defense` | `deliverables/05-model-defense` | `v0.6-model-defense` |
| 6. Blockchain Security | `feature/blockchain-security` | `deliverables/06-blockchain` | `v0.7-blockchain` |
| 7. Integrated HAT-FL | `feature/hatfl-integration` | `deliverables/07-integrated-hatfl` | `v0.8-integrated-hatfl` |
| 8. Final Evaluation | `feature/final-evaluation` | `deliverables/08-final-evaluation` | `v0.9-final-evaluation` |

## 2. Standard Milestone Release Workflow

1. Develop and verify tests on the milestone's `feature/*` branch.
2. Commit tested work on the feature branch.
3. Review and merge into `main` with `--no-ff`.
4. Create an immutable `deliverables/*` branch and annotated tag at that exact `main` merge commit.
5. Never commit subsequent development onto a `deliverables/*` branch.
