# HOROS PROBE-1 — Baseline Integration Matrix
## Synthesis of Prior Research Modules into HCTT-N

### 1. Matrix of Integrated Research Lines

| Research Milestone | Original Scope | Limitation Solved by HCTT-N | HCTT-N Integration Mechanism |
| :--- | :--- | :--- | :--- |
| **P4-T3 (Compliance Estimation)** | Passive compliance probe in 1D | Isolated reactive estimation, no action conditioning | Path 1 active probing channel directly predicts contact stiffness $k_c$ |
| **P5-T2 (Tactile Balancing)** | Heuristic 4-finger load sharing | Fixed finger ordering, cannot adapt to dynamic contact breaking | Permutation-equivariant contact encoder with active masking ($N \in \{3,4,5\}$) |
| **P5-T3 (N-Contact Generalization)** | Static contact classification for $N$ fingers | No temporal prediction or action conditioning | Multi-rate temporal transformer backbone conditioned on multi-contact tokens |
| **P5-T4R4 (Adaptive Preload Recovery)** | Reflexive heuristic recovery upon slip | Lacks physical world model foresight of slip consequences | Direct prediction of `time_to_slip`, `contact_loss_prob`, and `recovery_feasibility` |
| **Stage 3.4 (HCTT-256 Baseline)** | 4-finger rigid prediction, 5 heads | Rigid task interfaces, no active probing, no variable $N$ | Replaced with HCTT-N 12-head variable-contact physical world model |

### 2. Physical Intelligence Synthesis

Rather than operating as disconnected heuristic controllers, all physical parameters (friction, compliance, mass, load distribution, stability margin) are integrated into a single unified predictive state. The planning agent queries HCTT-N with prospective actions and receives immediate multi-horizon physical forecasts of contact stability and recovery feasibility.
