# P64.0 — Blockers & Pending Human Decisions

**Base Commit:** `88023e60f36e84a31650c33b8fac44e1a5bcd64c` (`origin/main`)

---

## 1. Governance Locks (`VERIFIED` / Mandatory)

| Flag | Value | Status |
|---|---|---|
| `TRAINING_PERMITTED` | `0` | `BLOCKED` |
| `EXECUTION_AUTHORIZED` | `0` | `BLOCKED` |
| `NEW_HOLDOUT_GENERATION` | `NOT_AUTHORIZED` | `BLOCKED` |
| `FINAL_HOLDOUT_EVALUATION` | `BLOCKED` | `BLOCKED` |
| `HCTT-N` (`12D` action contract) | `NOT_FROZEN` / `BLOCKED` | `BLOCKED` |
| `GR00T-G1` | `BLOCKED` | `BLOCKED` |

---

## 2. Pending Human Decisions (`REQUIRES_HUMAN_APPROVAL`)

| ID | Topic | Competing Options / Current Recommendation | Current Status |
|---|---|---|---|
| **D-01** | Research Track & Baseline Scope | Approve `HCTT-256` interface vs. register Novelty Gate active-probe qualification first (or reconciled sequence) | `PENDING_HUMAN_SIGN_OFF` |
| **D-02** | Operational-Mode Macro-F1 Gate | Dual `0.800` mandatory / `0.850` stretch `LCB95` on `macro_f1_all_5` vs. locked `0.85` (`contracts.py`) | `PENDING_HUMAN_SIGN_OFF` |
| **D-03** | Mass Identification Conditioning | `|a| > 0.05 m/s^2` dynamic conditioning (`UNIDENTIFIABLE` on static dwells) vs. unconditional `R^2 >= 0.60` | `PENDING_HUMAN_SIGN_OFF` |
| **D-04** | Training Objective | Locked 4-term distillation (`weight_distill=0.10`) default + 3-term ablation vs. 3-term primary | `PENDING_HUMAN_SIGN_OFF` |
| **D-05** | HCTT-N Inertia Head | Hybrid `ActivePhysicalProbingEstimator` Path 2 vs. neural inertia head | `PENDING_HUMAN_SIGN_OFF` |
| **D-06** | HCTT-N 12D Action Contract | Keep `NOT_FROZEN`/`BLOCKED`; `[0.0, 1.0]` vs `[-1.0, +1.0]` (post-inverse mask) for Ch 6–10; Ch 11 `[-10, +10] mm/s` | `PENDING_HUMAN_SIGN_OFF` |
| **D-07** | GR00T-G1 Tactile Gap | Two-stage separation `E1` (visual-kinematic) then `E2` (tactile humanoid) | `PENDING_HUMAN_SIGN_OFF` |
| **P64-DIR** | Research Direction Priority | Register Direction 1 (Safe Active Probe Qualification) before HCTT training vs. run HCTT-256 offline benchmark first | `REQUIRES_HUMAN_APPROVAL` |
