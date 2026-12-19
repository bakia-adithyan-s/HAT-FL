# HAT-FL System Architecture (Design Overview)

> **Status:** Active benchmark is **MNIST** (`28×28` grayscale, `10` classes) on `feature/m3-six-attack-redesign`. Milestones 0–2 are verified on MNIST, and Milestone 3 is redesigned around six attack families (`checkerboard`, `random_patch`, `noise`, `randblend`, `wanet`, `sig`) across `18` conditions (`C1`–`C6`, `A1`–`A6`, `J1`–`J6`). Defenses (`M4`–`M5`) and blockchain security (`M6`) remain planned. A multi-hospital medical dataset will be added later without modifying the core FL/defense design.

## 1. Operational Pipeline vs. Evaluation Pipeline

1. **Client Side (Local, Raw Data Never Leaves Client)**
   - Local partition from active dataset (`hatfl.data.mnist`)
   - *(Optional, attack simulation)* Pre-training pixel-space data poisoning (`hatfl.attacks.six_attacks`)
   - *(Planned M4)* Adaptive multi-resolution DCT/DWT defense (`hatfl.defenses.data`)
   - Local ResNet18 training in Flower `ClientApp` (`hatfl.models.resnet.create_resnet18_mnist`, `hatfl.federated`)
   - *(Optional, attack simulation)* Post-training model update scaling (`hatfl.attacks.model_poisoning`)
   - *(Planned M6)* Cryptographic hashing and digital signature generation (`hatfl.security`)

2. **Server Side (Flower `ServerApp` / Strategy)**
   - *(Planned M6)* Signature, Merkle-root, and Proof-of-Authority ledger verification (`hatfl.security`) — proves update **integrity and origin**, not benignity
   - *(Planned M5)* Update feature extraction, heterogeneity-aware normalization, temporal anomaly detection, and robust aggregation (`hatfl.defenses.model`)
   - Active baseline aggregation: sample-weighted `FedAvg` via `LoggingFedAvg` (records per-client norms and participation)

3. **Evaluation Pipeline (Offline / Post-Round)**
   - Clean accuracy, Macro-F1, Weighted-F1, per-class metrics, triggered ASR, and per-source-class ASR (`hatfl.evaluation`, `hatfl.attacks.evaluation`)
   - Kept decoupled from operational defense decisions; official MNIST test set remains strictly isolated.

## 2. External Storage Boundary

All datasets, experiment outputs, and checkpoints reside outside `D:\bakia\projects\HAT-FL` and are resolved via [`src/hatfl/utils/paths.py`](../src/hatfl/utils/paths.py) using `pathlib.Path`.
