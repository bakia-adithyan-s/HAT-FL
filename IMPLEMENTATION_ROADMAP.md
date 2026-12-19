# HAT-FL Implementation Roadmap

This roadmap tracks each milestone, its branch, release snapshot, and status. Historical released tags remain immutable in Git history; the active benchmark is **MNIST** (`feature/m3-six-attack-redesign`) pending integration of a multi-hospital medical dataset.

| Milestone | Feature Branch | Deliverable Branch | Tag | Status |
|---|---|---|---|---|
| 0. Project Foundation | `feature/project-foundation` | `deliverables/00-foundation` | `v0.1-foundation` | **Complete** (released) |
| 1. Dataset Preparation *(historical + MNIST)* | `feature/dataset-preparation` / `feature/mnist-evaluation` | `deliverables/01-ham10000` *(archived)* | `v0.2-ham10000` *(archived)* | **Complete** (MNIST active) |
| 2. Flower FL Baseline | `feature/flower-baseline` / `feature/mnist-evaluation` | `deliverables/02-fl-baseline` *(archived)* | `v0.3-fl-baseline` *(archived)* | **Complete** (MNIST `mnist_baseline_20c_5r`: `97.83%` acc / `97.85%` MF1) |
| 3. Redesigned M3 Six-Attack Suite (MNIST) | `feature/m3-six-attack-redesign` | *(pending approval)* | *(pending approval)* | **In Progress / Verification** |
| 4. Adaptive DCT/DWT Data Defense | `feature/dct-dwt-defense` | `deliverables/04-data-defense` | `v0.5-data-defense` | Pending |
| 5. Heterogeneity & Temporal Model Defense | `feature/model-defense` | `deliverables/05-model-defense` | `v0.6-model-defense` | Pending |
| 6. Blockchain Integrity & PoA Security | `feature/blockchain-security` | `deliverables/06-blockchain` | `v0.7-blockchain` | Pending |
| 7. Integrated HAT-FL Pipeline | `feature/hatfl-integration` | `deliverables/07-integrated-hatfl` | `v0.8-integrated-hatfl` | Pending |
| 8. Final Evaluation & Ablations | `feature/final-evaluation` | `deliverables/08-final-evaluation` | `v0.9-final-evaluation` | Pending |

## Active M3 Redesign Scope (`feature/m3-six-attack-redesign`)

- Remove discontinued dataset code/configs/scripts/tests from the active repository while preserving shared utilities and immutable Git history.
- Evaluate `6` trigger families on native `28×28` grayscale MNIST (`target="0"`, malicious `[0, 1, 2, 3]`, `10%` non-target poison rate, `2.0×` trainable-parameter scaling, `scale_buffers=false`, `5` rounds):
  1. `checkerboard` (`C1`, `A1`, `J1`)
  2. `random_patch` (`C2`, `A2`, `J2`)
  3. `noise` (`C3`, `A3`, `J3`)
  4. `randblend` (`C4`, `A4`, `J4`)
  5. `wanet` (`C5`, `A5`, `J5`)
  6. `sig` (`C6`, `A6`, `J6`)
- Archive `5` paired clean/triggered PNGs per family (`m3_attack_evidence/`), actual captured before/after model update tensors and per-layer L2 norms (`m3_attack_evidence/model_scaling/`), full CSV/YAML/JSON results, graphs, logs, and `MNIST_M3_SIX_ATTACKS_IMPLEMENTATION_REPORT.md`.
