# PROBE-1 EXP-001 — Pilot-03 Preparation Audit

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-exp001-smoke04-remediation`  
**Base Commit:** `44d09221ff30fd25d61c5c59ba5775eecf83aa12`  
**Smoke-10 Validation:** `PASS` (commit `63334ae`, report [PROBE1_EXP001_SMOKE10_VALIDATION_REPORT.md](./PROBE1_EXP001_SMOKE10_VALIDATION_REPORT.md))  

---

## 1. Preserved Baseline Verification

- **Smoke-10 report:** Present at `Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE10_VALIDATION_REPORT.md`.
- **Controller fix (`286f47b`):** Intact in `Research-003/src/probe1_3d/franka_peginhole_controller.py` — uniform direction-preserving joint acceleration/velocity scaling, bounded `_q_ref` posture integration, and `disable_gravity=True`.
- **Filtered peg-wall contact sensing (`3f38bea`):** Intact in `Research-003/src/probe1_3d/isaac_live_scene.py` (`extract_filtered_peg_wall_contact_force`, excluding `panda_hand` / `FixedJoint` coupling forces from `net_forces_w`).
- **Pinned runtime:** Isaac Sim `5.1.0`, Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), `franka` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`), Python `3.11.11`, Modal image `im-wL9XuJayzChwRHFFcTmd43`.
- **Frozen GRU baseline:** `Probe1ModelConfig` in `Research-003/src/probe1_3d/probe1_pytorch_world_model.py` is unchanged (`architecture="gru"`, `history_len=10`, `horizon=10`, `hidden_dim=128`, `num_layers=2`, `seed=3402026`).

---

## 2. Geometry & Insertion Evaluation Fixes

Previously, `evaluate_episode_outcome()` in `franka_peginhole_controller.py` measured `inserted_depth = hz - float(final_pos[2])` using `obj_pos_history[-1]` (the peg **center**, `0.030 m` above the peg tip for `length_m = 0.060`). When the peg tip is `0.020 m` inside the `0.035 m` hole, the peg center is at `z = 0.045 m`, which produced `-0.010 m` instead of `+0.020 m`.

Implemented in this preparation:
- `compute_peg_tip_pos_w()` and `compute_peg_geometry_metrics()` in `Research-003/src/probe1_3d/isaac_live_scene.py` compute and return `ee_pos_m`, `peg_center_pos_m`, `peg_tip_pos_m`, `hole_mouth_pos_m`, `hole_depth_m`, `insertion_depth_m`, `radial_alignment_error_m`, and `peg_wall_contact_force_n`.
- `evaluate_episode_outcome()` accepts `peg_tip_pos_history` and measures insertion depth and radial alignment at the actual peg tip relative to the hole mouth (`(0.50, 0.0, 0.035)`).
- `IsaacLabEpisodeBackend.run_episode()` records `geometry_summary` (including `max_insertion_depth_m`) in `collection_manifest.json` per episode.

---

## 3. Shutdown Behavior Audit (Smoke-10 `shutdown_timed_out=true`)

In `smoke-10`, `IsaacLabEpisodeBackend.close()` recorded `shutdown_duration_seconds = 15.007` and `shutdown_timed_out = true`:
- `IsaacLabEpisodeBackend.close()` runs `sim.stop()` and `simulation_app.close()` inside a daemon thread (`isaac-sim-close`) with `timeout_seconds = 15.0`.
- When Omniverse Kit hangs during `simulation_app.close()`, `run_phase043_collection.py` flushes stdout/stderr and calls `os._exit(rc)` after all HDF5 and SHA-256 manifest artifacts are persisted.
- **Safety for 12-episode Pilot-03:** Because `run_isolated_pilot_orchestration()` spawns one **isolated OS subprocess per unique `scene_hash`**, `os._exit(rc)` guarantees OS-level reclamation of GPU/PhysX/Kit resources after each worker. Shutdown timeouts **do not** accumulate across episodes in a single process, and no zombie child processes remain. Each worker takes ~`15s` for bounded shutdown (`12 * ~27s ≈ 324s` total, fitting within the `720s` subprocess budget of a `900s` Modal lifecycle).
