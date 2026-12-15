# HOROS PROBE-1 — Phase 0.4.9 Training Contract Audit Report

**Compute Used:** CPU-only (`$0.00` GPU credits consumed).

---

## 1. Audited & Closed Gaps from Phase 0.4.8
1. **Silent zero-padding removed:** `probe1_data_adapter.py` no longer silently fills missing `object_lin_vel_m_s`, `object_ang_vel_rad_s`, or `PhysicalContextSpec` with zeros; missing required fields fail closed or set explicit `0.0` availability masks.
2. **Action representation mixing blocked:** Mixed `ee_delta_pose_world_m_rad` and `joint_pos_target_rad` episodes raise `ValueError`.
3. **Masked normalization enforced:** `fit_masked_train_normalizer()` computes channel mean/std strictly over unmasked training elements (`obs_feature_mask`, `state_mask`).
4. **Exact training resume implemented:** `probe1_training_pipeline.py` saves and restores `state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `best_epoch`, `best_val_loss`, `normalizer_state`, `torch_rng_state`, `numpy_rng_state`, `dataset_sha256`, and `config_sha256`, recording `resume_mode` (`fresh | exact_resume | warm_start`) in `training_manifest.json`.
5. **Adversarial verification:** All 9 adversarial fixtures pass in `test_phase049_data_integrity.py`.
