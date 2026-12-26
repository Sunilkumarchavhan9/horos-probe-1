# HOROS PROBE-1 — Phase 1.5 World Model Dataset Schema & Audit

- **Adapter:** `Research-003/src/probe1_world_model/dataset_adapter.py` (`probe1_world_model_dataset_v0.0.1`)
- **Causal Inputs (`CanonicalWindow`):** `hist_q_rad (10,7)`, `hist_dq_rad_s (10,7)`, `hist_peg_tip_pos_m (10,3)`, `hist_peg_tip_vel_m_s (10,3)`, `hist_hole_rel_pos_m (10,3)`, `hist_mask (10,)`, `future_q_target_rad (H,7)`, `future_action_mask (H,)`.
- **Evaluation-Only Targets:** `target_q_rad`, `target_dq_rad_s`, `target_peg_tip_pos_m`, `target_hole_rel_pos_m` (never passed to predictor).
- **Missing Signals (Explicitly Masked, Never Fabricated):** `contact_force_n` at 100 Hz (`UNAVAILABLE_AT_100HZ`), `applied_joint_efforts_nm` (`UNAVAILABLE`), `wrench_6d` (`UNAVAILABLE`), raw 100 Hz `dq` (`ESTIMATED_FD_100HZ`).
- **Sufficiency Assessment:** Smoke-22, Smoke-24, and Smoke-26 (3 episodes total, simulator-only) are sufficient **only** for integration and regression testing — **not** for training or claiming frontier generalization.
