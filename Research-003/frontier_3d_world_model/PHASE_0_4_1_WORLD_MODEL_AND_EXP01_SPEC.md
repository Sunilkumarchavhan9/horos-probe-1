# HOROS PROBE-1 — Phase 0.4.1 World Model Specification & Experiment 01

**Branch:** `research/probe1-phase0-4-1-world-model-spec`
**Authoritative Modules:** `Research-003/src/probe1_3d/world_model_interface.py`, `Research-003/src/probe1_3d/experiment01_protocol.py`

---

## 1. Concise Repository Audit

| Area | What Exists | Experimentally Validated | Unverified | Reuse for Exp 01 | Next to Implement |
|---|---|---|---|---|---|
| **Research-002 (HCTT-256)** | Frozen `v1`, `exp3a_v2`, `exp3b_v1` checkpoints, 15D state/wrench pipeline | Exp 3B offline Stage 3 eval (`IMPROVED_OVER_EXP3A_BUT_REGRESSIONS_REMAIN`) | Generalization to 3D RGB-D & new Franka env | `HCTT15DNonPrivilegedAdapter` & `HCTT256BaselineWrapper` | Load frozen Exp 3B checkpoint on collected Exp 01 trajectories |
| **Research-003 (Sim & Infra)** | `isaac_live_scene.py`, `modal_sim_app.py`, `phase03g_qualification.py`, `dataset_schema.py`, `data_storage.py` | CPU config, approval gates, detached SHA-256 manifest, leakage firewall | Live Modal `L40S` Isaac Sim `5.1.0` / Vulkan / RTX rendering | `LivePegInHoleSceneSpec`, HDF5 storage, split firewall | Authorized Modal `L40S` live qualification + trajectory collection |
| **Sensors** | `ContactSensorCfg` (`net_forces_w`), `wrist_rgbd`, `workspace_rgbd` | Static tensor/shape/SO(3) validators | Live camera FOV, live `net_forces_w`, `wrench_6d` (`NOT_IMPLEMENTED`), `tactile_sensor` (`NOT_IMPLEMENTED`) | `validate_rgbd_sensor_output`, `validate_contact_and_wrench_outputs` | Wire `wrench_6d` joint sensor & verify live RGB-D |

---

## 2. PROBE-1 Mathematical World Model

$$p_\theta(s_{t+1:t+H}, f_{t+1:t+H}, m_{t+1:t+H} \mid o_{t-k:t}, a_{t:t+H-1}, c)$$

- **Observed ($o_{t-k:t}$):** Joint positions/velocities (`rad`, `rad/s`), EE pose/vel (`m`, `m/s`), RGB-D frames (when available), contact forces (when available). Strictly causal: `obs_timestamps_s[-1] <= action_timestamps_s[0]`.
- **Estimated State ($s_{t+1:t+H}$):** Future robot + object state (`q`, `dq`, `ee_pos`, `obj_pos`, `obj_vel`) with aleatoric uncertainty `state_uncertainty_std > 0`.
- **Actions ($a_{t:t+H-1}$):** `ee_delta_pose_world_m_rad` (`[m, rad]`) or `joint_pos_target_rad` (`rad`) at `100 Hz` (`5` substeps per `20 Hz` observation).
- **Physical Context ($c$):** Known mass (`kg`), friction (`static`, `dynamic`), geometry (`peg_radius_m`, `hole_radius_m`), gravity (`9.81 m/s^2`); privileged ground truth is excluded from non-privileged baseline inputs.
- **Limitations:** `f_{t+1:t+H}` (`wrench_6d`) and `tactile_sensor` remain `NOT_IMPLEMENTED` until physically wired in Isaac Sim; no future observations are permitted in inputs.

---

## 3. Experiment 01 — Franka Peg-in-Hole Physical Dynamics

- **Controlled Variations:** `object_mass_kg`, `static_friction`/`dynamic_friction`, `initial_alignment_offset_m`, `hole_radius_m`/`peg_radius_m`, robot start config, and action magnitude/duration.
- **Leakage-Free Splits (`build_leakage_free_exp01_splits`):** Grouped by `(environment_config_hash, episode_id)` so held-out physical configurations appear exclusively in `test` (unseen mass/friction/alignment), with automated checks for episode, trajectory, physical-config, adjacent-window, future-label, and duplicate leakage.
- **Baselines (`WorldModelProtocol`):**
  1. `PersistenceZeroDeltaBaseline`
  2. `MLPDynamicsPredictor`
  3. `GRUDynamicsPredictor`
  4. `HCTT256BaselineWrapper`
- **Evaluation Metrics (`evaluate_world_model_predictions`):** Multi-horizon state MSE/MAE (`horizon_1_mse`, `horizon_final_mse`, `per_horizon_mse`), `gaussian_nll`, `normalized_z_rms`, `mode_classification_accuracy`, and explicit `NOT_IMPLEMENTED_OR_UNAVAILABLE` for missing force/tactile targets. Acceptance thresholds remain `TBD` until live trajectories are collected.

---

## 4. Interactive Learning Loop (Design Only)

`InteractiveLearningLoopProtocol` defines the 10-step observe -> estimate -> predict -> authorized-sim-act -> observe -> compare -> error -> controlled-update -> evaluate -> retention-check loop. Online learning and continual catastrophic-forgetting evaluation are **not yet executed** (`NOT_IMPLEMENTED`).
