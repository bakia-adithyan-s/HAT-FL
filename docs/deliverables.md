# Deliverables & Git Branching Strategy

HAT-FL uses a **feature branch → `main` → immutable deliverable branch + annotated tag** workflow so every completed milestone can be inspected or recovered independently.

Current repository branches: `main` (integration branch) and `feature/project-foundation` (active development branch). Deliverable snapshots (`deliverables/*`) and release tags are created **only after** reviewing and merging a completed feature branch into `main`; `deliverables/00-foundation` and `v0.1-foundation` do **not** yet exist.

## 1. Branch & Snapshot Mapping

| Milestone | Feature Branch | Immutable Deliverable Branch | Tag |
|---|---|---|---|
| 0. Project Foundation | `feature/project-foundation` | `deliverables/00-foundation` | `v0.1-foundation` |
| 1. Dataset Preparation | `feature/dataset-preparation` | `deliverables/01-ham10000` | `v0.1-ham10000` |
| 2. Flower FL Baseline | `feature/flower-baseline` | `deliverables/02-fl-baseline` | `v0.2-fl-baseline` |
| 3. Joint Backdoor Attacks | `feature/backdoor-attacks` | `deliverables/03-backdoor-attacks` | `v0.3-backdoor-attacks` |
| 4. Adaptive DCT/DWT Defense | `feature/dct-dwt-defense` | `deliverables/04-data-defense` | `v0.4-data-defense` |
| 5. Model Defense | `feature/model-defense` | `deliverables/05-model-defense` | `v0.5-model-defense` |
| 6. Blockchain Security | `feature/blockchain-security` | `deliverables/06-blockchain` | `v0.6-blockchain` |
| 7. Integrated HAT-FL | `feature/hatfl-integration` | `deliverables/07-integrated-hatfl` | `v0.7-integrated-hatfl` |
| 8. Final Evaluation | `feature/final-evaluation` | `deliverables/08-final-evaluation` | `v0.8-final-evaluation` |

> **Tag numbering note:** Milestone 0 (`v0.1-foundation`) and Milestone 1 (`v0.1-ham10000`) share the `v0.1-*` prefix while remaining distinct tag names; subsequent milestone tags (`v0.1-ham10000` through `v0.8-final-evaluation`) are retained unchanged pending any future explicit release-scheme decision.

## 2. Standard Milestone Release Workflow

1. Develop and verify tests on the milestone's `feature/*` branch.
2. Commit tested work on the feature branch.
3. Review and merge into `main` with `--no-ff`.
4. Create an immutable `deliverables/*` branch and annotated tag at that exact `main` merge commit.
5. Never commit subsequent development onto a `deliverables/*` branch.
