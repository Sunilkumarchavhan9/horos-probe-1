# HOROS PROBE-1 — P63.4 Formal Research Decision Report

**Branch:** `research/probe1-p634-research-decisions`  
**Base (`origin/main`):** `d2055c9`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## Executive Summary

P63.4 reconciles all seven open research decisions (`D-01` through `D-07`) from `p63_3_decision_register.md` against the live codebase. All recommendations remain **`PENDING_HUMAN_SIGN_OFF`** and do **not** authorize training, dataset generation, or holdout evaluation.

1. **D-01 (First Experimental Track):** Recommend **Track A (`HCTT-256`)** as the first experimental baseline (`1,500` compatible simulated episodes on disk, frozen `B1`–`B4` comparators, `HCTTReadOnlyEvaluator`). Keep `HCTT-N` and `GR00T-G1` as independent tracks.
2. **D-02 (Contact-Mode Macro-F1):** Recommend dual gate **`0.800` mandatory ($\text{LCB}_{95\%}$) / `0.850` stretch** with mandatory per-class reporting across Modes 0–4 (and separate Gate 4.7A for Modes 5–6), while preserving `0.85` locked in `contracts.py` until human sign-off.
3. **D-03 (Mass Identification):** Recommend dynamic-segment conditioning (`|a| > 0.05 m/s^2`) for mass $R^2$, reporting unqualified/static segments as `UNIDENTIFIABLE` rather than prediction failures.
4. **D-04 (Training Objective):** Preserve the locked **4-term teacher-distillation objective** (`LOCKED_HCTT_CONFIG`) as default; treat the 3-term teacher-free config (`EXPERIMENTAL_3TERM_OBJECTIVE_CONFIG`) as a controlled ablation.
5. **D-05 (HCTT-N Inertia Head):** Adopt a **hybrid estimator/model architecture** retaining rotational inertia identification in `ActivePhysicalProbingEstimator` (Path 2) rather than adding an ungrounded neural inertia head in P63.4.
6. **D-06 (HCTT-N 12D Action Semantics):** Define a candidate 12D Cartesian wrist + hand-synergy embodiment contract, but **retain `HCTT-N` as `BLOCKED`** until a physics simulator / embodiment spec is formally approved and generates matching 12D/21D episodes.
7. **D-07 (GR00T-G1 Tactile Gap):** Enforce strict two-stage separation between **E1** (GR00T visual-kinematic acquisition & evaluation) and **E2** (tactile/F-T humanoid simulation or hardware). Never fabricate tactile/F-T from RGB.
