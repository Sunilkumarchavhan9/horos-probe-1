# PROBE-1 EXP-001 — Scientific Dataset Qualification Specification

## 1. Purpose

Structural validation (`validate_probe1_dataset.py`) verifies HDF5 schema, timestamps, quaternions, SHA-256 manifest integrity, and config-disjoint splits. However, a structurally valid dataset can still lack physical interaction dynamics (for example, `pilot-02` had 12/12 `high_contact_jam` in `0.50 s` and `smoke-10` had `10` frames, which cannot yield a `history_len=10, horizon=10` causal window).

`Research-003/src/probe1_3d/scientific_qualification.py` implements `evaluate_scientific_dataset_qualification()`, exposed via `validate_probe1_dataset.py --scientific-report` (and `--require-scientific-qualification`).

---

## 2. Measured Qualification Criteria

1. **Episode & Frame Volume:** `episode_count`, `episode_duration_s` (`min`, `max`, `mean`), `total_valid_obs_frames`.
2. **Stage & Transition Coverage (Collection-Level):** Episode counts and frame counts for `approach` (mode 0), `alignment` (mode 1), `contact` (mode 2), `insertion` (mode 3), and `recovery` (`recovery_labels > 0`). Missing stages are listed explicitly in `missing_transitions`.
3. **Outcome & Termination Distribution:** Counts by `episode_outcome` (`SUCCESS`, `FAILED`, etc.) and `termination_reason`.
4. **Contact Sensor Sanity & Availability:** Verifies `contact_net_force_n` is available and finite across all episodes and checks early free-air approach frames against `free_air_force_max_n = 0.5 N`.
5. **Actual Peg-Tip Insertion Depth:** Computes `hole_mouth_z_m - peg_tip_z_m` from `obj_pos_m` and `obj_quat_wxyz` across every step, reporting `max_across_episodes`, `final_max_m`, and `final_min_m`.
6. **Configuration Diversity & Split Separation:** Counts unique `config_id`, masses, friction pairs, and alignment offsets, and verifies train/val/test config disjointness.
7. **Usable Causal Windows:** Computes exact window counts for `history_len=10, horizon=10` (`>= 20` observation frames = `>= 100` control steps at `100 Hz` / `20 Hz`) per split (`train`, `val`, `test`, `total`).
