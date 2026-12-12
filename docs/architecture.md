# HAT-FL System Architecture (Design Overview)

> **Status:** Milestone 0 (Foundation). Modules described below are planned across Milestones 1–8; only `hatfl.utils` is implemented in this milestone.

## 1. Operational Pipeline vs. Evaluation Pipeline

1. **Client Side (Local, Raw Data Never Leaves Client)**
   - Local partition from HAM10000 (`hatfl.data`)
   - *(Optional, attack simulation)* Pre-training data poisoning (`hatfl.attacks.data_poisoning`)
   - Adaptive multi-resolution DCT/DWT defense (`hatfl.defenses.data`)
   - Local ResNet18 training in Flower `ClientApp` (`hatfl.models`, `hatfl.federated`)
   - *(Optional, attack simulation)* Post-training model poisoning (`hatfl.attacks.model_poisoning`)
   - Cryptographic hashing and digital signature generation (`hatfl.security`)

2. **Server Side (Flower `ServerApp` / Custom Strategy)**
   - Signature, Merkle-root, and Proof-of-Authority ledger verification (`hatfl.security`) — proves update **integrity and origin**, not benignity
   - Update feature extraction & heterogeneity-aware normalization (`hatfl.defenses.model`)
   - Temporal anomaly detection across rounds & robust scoring (`hatfl.defenses.model`)
   - Robust aggregation (`hatfl.defenses.model.aggregation`)

3. **Evaluation Pipeline (Offline / Post-Round)**
   - Clean accuracy, Attack Success Rate (ASR), detection FPR/FNR/AUROC, and system overhead (`hatfl.evaluation`)
   - Kept decoupled from operational defense decisions.

## 2. External Storage Boundary

All data, experiment outputs, and checkpoints reside outside `D:\bakia\projects\HAT-FL` and are resolved via [`src/hatfl/utils/paths.py`](../src/hatfl/utils/paths.py) using `pathlib.Path`.
