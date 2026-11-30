# HOROS PROBE-1 — Milestone P62.1 Research Specification
## Variable-Contact Action-Conditioned Physical World Model (HCTT-N)

### 1. Executive Summary & Objective

The objective of Milestone P62.1 is to advance HOROS PROBE-1 from isolated reactive controllers (P4-T3 compliance estimation, P5-T2 tactile balancing, P5-T3 N-contact generalization, P5-T4R4 adaptive preload recovery) toward a unified, action-conditioned, variable-contact physical world model (**HCTT-N**).

HCTT-N provides the foundational physical intelligence infrastructure that models multi-point physical interactions across variable contact topologies ($N \in \{3, 4, 5\}$ fingers), actively identifies unknown object dynamics through dual non-destructive probing pathways, and predicts multi-horizon physical consequences under proposed control actions without privileged simulation state leakage.

### 2. Scope & Research Boundary

- **Variable Contact Topologies**: Full permutation invariance for global object dynamics and permutation equivariance for localized contact dynamics across $N \in \{3, 4, 5\}$ contact pads with dynamic contact making/breaking.
- **Active Physical Probing**: Integration of Path 1 (tangential micro-probing for friction, local compliance, incipient slip) and Path 2 (controlled micro-lift for mass, inertia, load sharing).
- **Multi-Rate Temporal Hierarchy**: Causal mediation bridging 1000 Hz physics $\to$ 200 Hz tactile controller $\to$ 100 Hz HCTT world model with peak force and slip event preservation.
- **Governance Boundary**: Strict non-privileged input compliance (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, zero gradient steps, zero optimizer updates).

### 3. Quantitative Acceptance Targets

| Dimension | Target Metric | Acceptance Threshold | Stage 3 Baseline |
| :--- | :--- | :--- | :--- |
| **Contact Scalability** | Supported Fingers | $N \in \{3, 4, 5\}$ with active masking | Fixed $N=4$ |
| **Permutation Equivariance** | Per-contact outputs error | $< 10^{-5}$ under contact permutations | N/A (Ordered) |
| **Permutation Invariance** | Global physical heads error | $< 10^{-5}$ under contact permutations | N/A (Ordered) |
| **Peak Force Preservation** | Sub-sampling transient capture | $100\%$ capture of $>1$ ms impact peaks | Decimated (missed) |
| **Future Leakage** | Anti-causal signal leakage | Strict $0.0$ bitwise difference | Verified zero |
| **Output Expressivity** | Physical prediction heads | 12 decoupled physical heads | 5 heads (HCTT-256) |
| **Governance Locking** | Authorization invariants | `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` | Verified locked |
