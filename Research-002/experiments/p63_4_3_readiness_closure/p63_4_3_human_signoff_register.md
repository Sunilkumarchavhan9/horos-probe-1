# P63.4.3 — Human Sign-Off Register (D-01 through D-07)

**Base Commit:** `40c5eb8` (`origin/main`)  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`  
**Important:** All seven decisions below are **`PENDING_HUMAN_SIGN_OFF`**. Recommendations are **not** approvals.

---

## Summary Table

| ID | Topic | Current Recommendation | Current State |
|---|---|---|---|
| **D-01** | HCTT-256 Baseline Scope | Select **Track A (`HCTT-256`)** as 1st experimental baseline | `PENDING_HUMAN_SIGN_OFF` |
| **D-02** | Operational-Mode Evaluation Thresholds | Dual gate on `macro_f1_all_5` (Modes 0–4): `0.800` mandatory ($\text{LCB}_{95\%}$) / `0.850` stretch + per-class F1 & support | `PENDING_HUMAN_SIGN_OFF` |
| **D-03** | System-Identification Requirements | Condition mass $R^2$ on `|a| > 0.05 m/s^2`; report static/unqualified segments as `UNIDENTIFIABLE` | `PENDING_HUMAN_SIGN_OFF` |
| **D-04** | Teacher Distillation Objective | Preserve locked 4-term teacher-distillation objective (`weight_distill=0.10`) as default; 3-term as ablation | `PENDING_HUMAN_SIGN_OFF` |
| **D-05** | Inertia Estimation | Hybrid architecture (`ActivePhysicalProbingEstimator` Path 2); do not add neural inertia head | `PENDING_HUMAN_SIGN_OFF` |
| **D-06** | HCTT-N Action Semantics (12D) | Keep candidate 12D contract (`[0.0, 1.0]` Ch 6–10 preload preferred, `[-10, +10] mm/s` Ch 11) **`NOT_FROZEN`** and `HCTT-N` **`BLOCKED`** | `PENDING_HUMAN_SIGN_OFF` |
| **D-07** | GR00T-G1 Acquisition & Modality Limitations | Two-stage separation: `E1` (visual-kinematic acquisition/eval) then `E2` (tactile humanoid sim/hardware) | `PENDING_HUMAN_SIGN_OFF` |

---

## Detailed Decision Cards

### D-01 — HCTT-256 Baseline Scope
- **Decision Identifier:** `D-01`
- **Current Recommendation:** Prioritize Track A (`HCTT-256`: `15D/6D` Peg-in-Hole, `23D/5D` Compliant PreLift) as the first experimental baseline once training is authorized, while keeping `HCTT-N` and `GR00T-G1` independent.
- **Evidence & Document Paths:**
  - `Research-002/src/world_model_vnext/contracts.py`, `hctt.py`
  - `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`
  - `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_hctt256_dataset_audit.md`
  - `Research-002/experiments/p63_4_3_readiness_closure/p63_4_3_window_boundary_correction.md`
- **Unresolved Assumptions or Risks:** Single-gripper pure-Python simulation scope only; sim-to-real transfer is unvalidated; Stage 3 PreLift (`T=20`) does not support $H=20$ ($H_{\max}=11$), requiring `prelift_long` (`T=40`, $H_{\max}=31$) for $H=20$ PreLift; `NEW_HOLDOUT_GENERATION` (`N=240` blind holdout) remains `NOT_AUTHORIZED`.
- **Exact Decision Required from Human:** Approve (or reject/modify) `HCTT-256` as the first authorized experimental baseline scope, acknowledging its single-gripper sim-only boundary.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-02 — Operational-Mode Evaluation Thresholds
- **Decision Identifier:** `D-02`
- **Current Recommendation:** Use `macro_f1_all_5` (exposed as `mode_macro_f1_all_5`) over operational modes `0..4` (zero-support classes scored `0.0`), with `0.800` mandatory ($\text{LCB}_{95\%}$) and `0.850` stretch ($\text{LCB}_{95\%}$), always accompanied by per-class `f1` and `support`. Keep `contracts.py` (`0.85`) unchanged until signed.
- **Evidence & Document Paths:**
  - `Research-002/src/world_model_vnext/evaluator.py` (`_compute_multiclass_f1`, lines 98–134, 836)
  - `Research-002/src/world_model_vnext/contracts.py` (`contact_mode_macro_f1_min = 0.85`)
  - `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_review_findings.md`
  - `Research-002/experiments/p63_4_3_readiness_closure/p63_4_3_statistical_readiness_gaps.md`
- **Unresolved Assumptions or Risks:** `HCTTReadOnlyEvaluator` currently computes pooled timestep point estimates only and lacks episode-level stratified cluster bootstrap $\text{LCB}_{95\%}$; lowering the mandatory gate from `0.850` to `0.800` risks accepting weaker transient mode (`Mode 1`, `Mode 4`) accuracy unless per-class F1 is enforced.
- **Exact Decision Required from Human:** Approve (or reject) the `0.800` mandatory / `0.850` stretch $\text{LCB}_{95\%}$ dual gate on `macro_f1_all_5` and authorize future implementation of episode-level stratified cluster bootstrap CI in `evaluator.py`.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-03 — System-Identification Requirements (Mass Conditioning)
- **Decision Identifier:** `D-03`
- **Current Recommendation:** Condition mass identification $R^2$ on dynamic segments with `|a| > 0.05 m/s^2`; report static or unqualified segments as `UNIDENTIFIABLE`.
- **Evidence & Document Paths:**
  - `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`
  - `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_decision_status.md`
- **Unresolved Assumptions or Risks:** Acceleration must be directly logged or causally finite-differenced and low-pass filtered against sensor noise (e.g., ATI Nano17); unexcited static dwells remain fundamentally unidentifiable.
- **Exact Decision Required from Human:** Approve dynamic-excitation conditioning (`|a| > 0.05 m/s^2`) and explicit `UNIDENTIFIABLE` reporting for mass identification gates.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-04 — Teacher Distillation Objective
- **Decision Identifier:** `D-04`
- **Current Recommendation:** Preserve the locked 4-term teacher-distillation objective (`weight_distill = 0.10`) as the default training objective, and run the 3-term teacher-free objective (`weight_distill = 0.0`) as a controlled ablation.
- **Evidence & Document Paths:**
  - `Research-002/src/world_model_vnext/contracts.py`, `losses.py`
  - `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`
- **Unresolved Assumptions or Risks:** Requires verified teacher representation provenance whenever `distillation_active = True`.
- **Exact Decision Required from Human:** Confirm 4-term distillation default + 3-term controlled ablation policy.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-05 — Inertia Estimation
- **Decision Identifier:** `D-05`
- **Current Recommendation:** Retain the hybrid architecture where rotational inertia is estimated in `ActivePhysicalProbingEstimator` Path 2 ($\boldsymbol{\tau} = \mathbf{I}\boldsymbol{\alpha} + \boldsymbol{\omega}\times(\mathbf{I}\boldsymbol{\omega})$ with rank/SPD checks), and do not add a neural inertia head to `HCTTNWorldModel` (where `HCTTNReadOnlyEvaluator` reports `inertia` as `UNSUPPORTED`).
- **Evidence & Document Paths:**
  - `Research-002/src/world_model_vnext/hctt_n.py`, `hctt_n_evaluator.py`, `active_probing.py`
  - `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`
- **Unresolved Assumptions or Risks:** Path 2 requires multi-axis angular excitation and `COM_RELATIVE` lever arms.
- **Exact Decision Required from Human:** Approve keeping inertia estimation in `ActivePhysicalProbingEstimator` Path 2 rather than adding a neural inertia head.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-06 — HCTT-N Action Semantics (Channels 6–11)
- **Decision Identifier:** `D-06`
- **Current Recommendation:** Maintain the reconciled candidate 12D spec (Channels `6..10`: normal preload force `[0.0, 25.0] N`, `[0.0, 1.0]` normalization preferred with `0.0` inactive-slot consistency, or explicit post-inverse `contact_mask` multiplication if `[-1.0, +1.0]` is used; Channel `11`: tangential micro-probe velocity `[-10.0, +10.0] mm/s`) as **`NOT_FROZEN`**, and keep `HCTT-N` **`BLOCKED`** until an authorized 12D/21D embodied simulator generates valid multi-$N$ data.
- **Evidence & Document Paths:**
  - `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_hcttn_action_contract_review.md`
  - `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_action_normalization_review.md`
- **Unresolved Assumptions or Risks:** `0 / 1,500` existing episodes have 12D actions; no embodied multi-finger simulator in the workspace currently produces 12D actions; `[0.0, 1.0]` vs `[-1.0, +1.0]` for Channels 6–10 awaits sign-off before freezing.
- **Exact Decision Required from Human:** Confirm keeping `HCTT-N` `BLOCKED` and `NOT_FROZEN`, and select `[0.0, 1.0]` vs `[-1.0, +1.0]` (with post-inverse mask) for Channels 6–10 when an embodied simulator is scoped.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`

### D-07 — GR00T-G1 Acquisition & Modality Limitations
- **Decision Identifier:** `D-07`
- **Current Recommendation:** Enforce two-stage separation: `E1` (visual-kinematic acquisition and evaluation only) followed by `E2` (tactile humanoid simulation/hardware). Never fabricate tactile or force-torque signals from RGB.
- **Evidence & Document Paths:**
  - `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`
  - `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_decision_status.md`
- **Unresolved Assumptions or Risks:** `0` local `.h5` files currently exist; `tactile_sensor_arrays = false`, `wrist_force_torque = false`; `30 Hz` RGB vs `100 Hz` proprioception synchronization and missing base pose/depth remain unresolved.
- **Exact Decision Required from Human:** Approve the `E1` (visual-kinematic) / `E2` (tactile) separation policy for `GR00T-G1`.
- **Current State:** `PENDING_HUMAN_SIGN_OFF`
