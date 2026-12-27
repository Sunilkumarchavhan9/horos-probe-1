# HOROS PROBE-1 — Phase 1.9 Architecture & Interface Audit

- **Reused Backbone (Zero Duplication, Zero `Research-002` Edits):**
  - `RotaryPositionEmbedding` (`Research-002/src/world_model_vnext/hctt.py`)
  - `HCTTDecoderLayer` (6 layers, `d_model=256`, `num_heads=8`, `d_head=32`, `ffn_mult=4`)
  - `build_causal_history_future_mask` (strictly causal lower-triangular + left-pad isolation)
- **Native Franka Interface (`franka_7dof_joint_state_v1.0`):**
  - `hist_states`: `(B, 10, 14)` — `[q_rad[7], dq_rad_s[7]]`
  - `future_actions`: `(B, H_fut, 7)` — `[q_target_rad[7]]`, `H_fut ∈ [1, 20]`
  - Optional `hist_prev_actions`: `(B, 10, 7)`
  - Optional `hist_wrenches`: `(B, 10, 6)` + mandatory `hist_wrench_mask: (B, 10)` (masked entries replaced with safe zeros *before* linear projection so `NaN`/arbitrary values never leak).
- **Outputs:** `pred_next_states (B, H_fut, 14)`, `pred_state_deltas`, `pred_state_logvar` (clamped `[-10, 6]`), `pred_state_std_mean` (`uncertainty_calibrated: False`), `horizon_predictions` for `{1, 3, 5, 10, 20}`.
- **Why `Research-002` Was Untouched:** `TASK_INTERFACES` is locked to `compliant_prelift (23/5)` and `peg_in_hole (15/6)`. Building `FrankaHCTTWorldModel` in `Research-003` preserves 100% of `Research-002`'s frozen contracts and checkpoints.
