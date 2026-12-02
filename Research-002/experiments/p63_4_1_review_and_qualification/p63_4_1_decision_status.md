# HOROS PROBE-1 — P63.4.1 Decision Status Register

**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

| ID | Decision | P63.4.1 Closure / Status | Approval State |
|---|---|---|---|
| **D-01** | Research Track Priority | `HCTT-256` recommended as 1st experimental baseline (`1,500` episodes qualified at schema level, **training still unauthorized**). `HCTT-N` and `GR00T-G1` remain independent. | `PENDING_HUMAN_SIGN_OFF` |
| **D-02** | Contact-Mode Macro-F1 | Exact key specified: **`macro_f1_all_5`** (`mode_macro_f1_all_5` in report, Modes 0–4, zero-support class = `0.0`). `0.800` mandatory / `0.850` stretch ($\text{LCB}_{95\%}$); `evaluator.py` currently computes point estimates only (`LCB95` bootstrap is a future code item). `contracts.py` (`0.85`) unchanged. | `PENDING_HUMAN_SIGN_OFF` |
| **D-03** | Mass Identification | `\|a\| > 0.05 m/s^2` dynamic-segment conditioning; unqualified segments reported `UNIDENTIFIABLE`. | `PENDING_HUMAN_SIGN_OFF` |
| **D-04** | Training Objective | Locked 4-term teacher-distillation objective preserved as default; 3-term teacher-free as controlled ablation. | `PENDING_HUMAN_SIGN_OFF` |
| **D-05** | HCTT-N Inertia Head | Hybrid architecture (`ActivePhysicalProbingEstimator` Path 2); no neural head added in P63.4. | `PENDING_HUMAN_SIGN_OFF` |
| **D-06** | HCTT-N 12D Action Semantics | Channels 6–10 = normal preload force (`N`); Channel 11 = tangential micro-probe velocity (`mm/s`). Marked **`NOT_FROZEN`**; `HCTT-N` remains **`BLOCKED`**. | `NOT_FROZEN` / `PENDING_HUMAN_SIGN_OFF` |
| **D-07** | GR00T-G1 Tactile Gap | Two-stage separation: `E1` (visual-kinematic acquisition/eval) then `E2` (tactile humanoid sim/hardware). | `PENDING_HUMAN_SIGN_OFF` |
