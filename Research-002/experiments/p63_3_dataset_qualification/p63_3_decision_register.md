# HOROS PROBE-1 — P63.3 Decision Register

All unresolved scientific and engineering decisions are recorded below without silently choosing arbitrary values:

| ID | Decision Item | Competing Options | Impact | Current Status |
|---|---|---|---|---|
| **D-01** | **Immediate Training Priority (`HCTT-256` vs `HCTT-N`)** | Option A: Authorize Stage 4 training of `HCTT-256` on existing 1,500 compatible Stage 3/3.5 episodes.<br>Option B: Defer `HCTT-256` and first build a 12D/21D variable-contact simulator generator for `HCTT-N`. | Determines whether Stage 4 can begin immediately after holdout auth or requires a new data-generation milestone first. | **UNRESOLVED — Requires Research Lead Decision** |
| **D-02** | **Contact-Mode Macro-F1 Gate** | `0.85` single gate (`contracts.py`) vs. `0.800` mandatory / `0.850` stretch (`stage37_stage4_gate_matrix.md`). | Governs Stage 4.3 pass/fail criteria for mode classification. | **FLAGGED — Preserved `0.85` locked** |
| **D-03** | **Mass Identification Acceleration Conditioning** | Unconditional `R^2 >= 0.60` (`contracts.py`) vs. dynamic-segment conditioning (`\|a\| > 0.05 m/s^2`). | Prevents scoring physically unobservable static dwells as mass-ID failures. | **FLAGGED — Requires Approval** |
| **D-04** | **Training Objective (4-Term vs 3-Term)** | 4-term with teacher distillation (`weight_distill=0.10`, `LOCKED_HCTT_CONFIG`) vs. 3-term teacher-free (`weight_distill=0.0`, `EXPERIMENTAL_3TERM_OBJECTIVE_CONFIG`). | Determines whether Stage 4 requires teacher distillation targets. | **FLAGGED — 4-Term Locked** |
| **D-05** | **HCTT-N Inertia Prediction Head** | Keep `inertia` unsupported in `HCTTNWorldModel` (use `ActivePhysicalProbingEstimator` Path 2) vs. add a 13th `inertia` head to `HCTTNWorldModel`. | Affects Track D system-ID completeness in neural forward pass. | **UNRESOLVED — Requires Architecture Decision** |
| **D-06** | **Canonical 12D Action Semantics for `HCTT-N`** | Define exact mapping of the 12 action channels (e.g., 4x3 finger deltas vs 6D wrist + 6D grasp) and whether a simulator exists to produce them. | Required before any `HCTT-N` dataset can be generated. | **UNRESOLVED — Blocking `HCTT-N` Data** |
| **D-07** | **GR00T-G1 Tactile Gap Resolution** | Use GR00T-G1 strictly for visual-kinematic pretraining only vs. pair with Isaac Sim / MuJoCo tactile humanoid simulation (Gate E2). | Prevents silent tactile fabrication on real humanoids. | **UNRESOLVED — Gated on E1/E2** |
