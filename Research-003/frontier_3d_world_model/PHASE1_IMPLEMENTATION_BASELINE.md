# HOROS PROBE-1 — Phase 1 Implementation Baseline

**Repository:** `https://github.com/Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Current HEAD SHA:** `15729ea507909b6c75e516f905ba9ab2490be950` (`Merge branch 'main' into research/probe1-coupled-dynamics-telemetry`)  
**Phase 1 Base Commit:** `244ab379fc5ffc3e8781e1fa9da3f19fa614570b`  
**Accepted Smoke-25 Controller Commit:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (preserved, unmodified)  
**Frozen GRU SHA-256 (per project contract):** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`  
**Audit Date:** 2026-12-25  
**Scope:** Offline inspection only — no live Isaac Sim, Modal job, training, or Pilot-03 executed.

---

## 1. Existing Implementation Inventory

| Component | Path | Status | Summary |
| --- | --- | --- | --- |
| Coupled 7-DoF plant | `Research-003/src/probe1_3d/coupled_franka_plant.py` | **Implemented (effective model)** | `CoupledFrankaPlantConfig` + `CoupledFrankaPlant` (248 lines). SPD `M(q)` via rank-1 outer products coupling `(J0, J2, J6)` with `1 + 0.05 cos(q1 - q3)` modulation; linear velocity cross-coupling `coriolis_*`; static bias + optional peg gravity on `(J1, J3, J5)`; smooth Coulomb (`tanh`) + viscous friction; saturated PD actuator; semi-implicit Euler at `dt=0.002 s`, `decimation=5`. |
| Read-only actuator telemetry | `Research-003/src/probe1_3d/live_actuator_telemetry.py` | **Implemented (standalone, not yet wired)** | Schema `probe1_actuator_telemetry_v1.0` (172 lines). `extract_actuator_config_snapshot`, `capture_articulation_step_telemetry`, `write_actuator_telemetry_sidecar`. Uses `None` + `"UNAVAILABLE"` for missing signals; never mutates source arrays/tensors. |
| Live scene spec | `Research-003/src/probe1_3d/isaac_live_scene.py` | **Existing (read-only audited)** | 748 lines. Uses `FRANKA_PANDA_CFG.replace(...)`, `disable_gravity = True` on robot links, peg `mass = 0.350 kg` with gravity enabled by default, `UsdPhysics.FixedJoint` offset `(0, 0, 0.1334) m`, `physics_dt = 0.002 s`, `decimation = 5`. |
| Trajectory collector | `Research-003/src/probe1_3d/trajectory_collector.py` | **Existing (uninstrumented for actuators)** | 1,617 lines. Writes `q_target` directly to `franka.set_joint_position_target(cmd_t)`; currently does not invoke `live_actuator_telemetry.py`. |
| Coupled calibration runner | `Research-003/scripts/calibrate_coupled_franka_plant.py` | **Implemented (depends on local `experiments/`)** | 394 lines. Fits 15 parameters (`c02, c06, c26, cor_06, cor_26, cor_60, kp0, kp2, kp6, kd0, kd2, kd6, b0, b2, b6`) via `scipy.optimize.least_squares`; runs 3-fold LOSO across Smoke-22/24/26; compares Models A/B/C/D; replays closed-loop Smoke-25; writes JSON + SVG plots. |
| Diagonal calibration runner | `Research-003/scripts/calibrate_franka_7dof_plant.py` | **Implemented (depends on local `experiments/`)** | 387 lines. Per-joint diagonal PD + bias + Coulomb calibration baseline. |
| Unit tests | `Research-003/tests/test_coupled_plant_and_telemetry.py` | **Implemented (4 tests)** | Covers SPD `M(q)`, J0→J6 coupling transfer, deterministic rollout & limit clipping, and read-only telemetry snapshot / `None` handling / sidecar JSON round-trip. |
| Prior reports | `Research-003/frontier_3d_world_model/` | **Committed** | `PROBE1_EXP001_ACTUATOR_CONFIGURATION_AUDIT.md`, `PROBE1_EXP001_CALIBRATED_PLANT_REPORT.md`, `PROBE1_EXP001_COUPLED_ARTICULATION_DESIGN.md`, `PROBE1_EXP001_COUPLED_PLANT_CALIBRATION_REPORT.md`, `PROBE1_EXP001_LIVE_TELEMETRY_INSTRUMENTATION_REPORT.md`, `PROBE1_EXP001_POST_SMOKE26_FORENSIC_REPORT.md`. |
| Raw Smoke-22/24/26 artifacts & calibration outputs | `Research-003/experiments/` | **MISSING in repo clone** | Directory does not exist in this clone and has no git history on `origin` (`.gitignore` does not exclude it, so it was not committed). |

---

## 2. Environment & Verification Blockers

1. **Missing `Research-003/experiments/` artifacts in this clone:**
   - Required by `calibrate_coupled_franka_plant.py`:
     - `phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000_{telemetry.json,h5}`
     - `phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_{telemetry.json,h5}`
     - `phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000_{telemetry.json,h5}`
     - `plant_calibration_smoke22_24_26/calibrated_plant_params.json`
2. **No Python interpreter installed on this host:**
   - Only the WindowsApps Microsoft Store alias (`python3.exe`) exists; no `python`, `pytest`, `uv`, `conda`, or WSL distribution is installed.
   - As a result, `pytest` and calibration scripts **were not executed** in this session.

---

## 3. Existing Test Coverage Audit

- `Research-003/tests/` contains 59 test files including `test_coupled_plant_and_telemetry.py` (4 tests).
- Prior reported results in committed reports (not re-verified in this session due to missing Python):
  - `test_coupled_plant_and_telemetry.py`: `4 passed in 3.62s` (`PROBE1_EXP001_LIVE_TELEMETRY_INSTRUMENTATION_REPORT.md`)
  - Full `Research-003/tests` (pre-`244ab37`): `361 passed, 3 skipped in 28.95s` (`PROBE1_EXP001_POST_SMOKE26_FORENSIC_REPORT.md`)
- **Missing offline tests relative to Phase 1 requirements:**
  - Conservative energy behavior check (zero friction/damping/bias/actuator work).
  - Friction torque behavior (sign, `tanh` smoothing, viscous term).
  - Joint-limit enforcement edge cases (lower & upper bounds, velocity clamping).
  - Coordinate transformation / FK consistency in plant rollout.
  - Exhaustive per-field telemetry schema test (all 13 step fields + all solver/actuator fields, `NaN`/`Inf` → `null`, deterministic serialization & SHA-256 hash).
  - Timestamp and `step_idx` alignment / monotonicity checks.
  - Calibration reproducibility and held-out LOSO smoke test.
  - Sidecar telemetry write/read verification with unavailable `joint_names`, `velocity_targets`, and `contact_force_n`.

---

## 4. Missing Capabilities & Gaps

### `coupled_franka_plant.py`
- Currently an **effective** SPD model, not a URDF-derived rigid-body model (`M_urdf(q)` and Christoffel-consistent `C(q, q_dot)` are unavailable without the Franka Panda URDF and link inertial tensors).
- `coriolis_torque` is currently linear cross-damping in `dq` (not quadratic in `dq` / skew-symmetric `M_dot - 2C`), so it does not conserve kinetic energy in the unforced case.
- Semi-implicit Euler is used (comment on line 125 mentions `RK2/substep` — minor docstring mismatch to correct).
- `rollout_open_loop` returns `q_rad`, `dq_rad_s`, `tau_act`, `saturated`, but does not yet expose `q_acc` or per-joint saturation flags.

### `live_actuator_telemetry.py`
- Not yet wired into `trajectory_collector.py` (intentionally left unwired until owner authorization for a diagnostic run, or behind a read-only opt-in flag).
- Missing explicit fields requested in Phase 1 spec:
  - `joint_names` and joint ordering
  - `velocity_targets_rad_s` (currently only `joint_targets_rad` for position)
  - `units` metadata block
  - explicit finite-value check summary / `non_finite_count`
  - deterministic JSON serialization (`sort_keys=True`) + SHA-256 digest helper
  - `availability` entries for `peg_tip_pos_m`, `cartesian_vel_m_s`, `contact_force_n`, `collision_state`

### Calibration & Reporting
- `calibrate_coupled_franka_plant.py` uses `C_diagonal_calibrated` from the 3-run `calibrated_plant_params.json` (in-sample advantage) rather than refitting `C` per LOSO fold.
- Does not emit a machine-readable comparison CSV or dataset manifest with SHA-256 hashes (though it computes hashes inside `load_smoke`).
- Required Phase 1 reports still to be created once code & verification run:
  - `PHASE1_COUPLED_DYNAMICS_DESIGN.md`
  - `PHASE1_TELEMETRY_SCHEMA.md`
  - `PHASE1_CALIBRATION_REPORT.md`
  - `PHASE1_COUPLED_PLANT_VALIDATION_REPORT.md`
  - `PHASE1_IDENTIFIABILITY_REPORT.md`

---

## 5. Known Model Limitations (From Committed Reports)

- **Identifiability:** The 15-parameter coupled fit in `244ab37` is severely ill-conditioned (`Jacobian cond = 5,252.75` full 3-run; `2,165.85` Exp A; `1,061.80` Exp B; `732.58` Exp C) because `joint_efforts_nm`, raw `100 Hz` `joint_vel`, and `FRANKA_PANDA_CFG` constants are missing from Smoke-22/24/26.
- **Physical separation:** Physical `stiffness`, `damping`, `armature`, `effort_limit`, and `friction` are **not** separately identifiable from existing `q_current`/`q_target` telemetry alone — only effective acceleration-level ratios are.
- **Smoke-26 held-out mismatch (Exp A):** `D_coupled_articulation` produces non-zero `J0/J6` saturation (`[84, 0, 140]` vs. true `[261, 133, 261]`), unlike `A/B/C` (`[0, 0, 0]`), but worsens final XY error (`49.30 mm` vs. true `9.93 mm`) and velocity RMSE (`0.07789` vs. `0.04440 rad/s` for in-sample `C`).

---

## 6. Exact Phase 1 Execution Plan (Once Blockers Are Resolved)

1. **Unblock environment:**
   - Install Python 3.10+ (with `numpy`, `scipy`, `pytest`, `h5py`) on this host, **or** run in an environment that has it.
   - Provide/restore `Research-003/experiments/` containing original read-only Smoke-22, Smoke-24, and Smoke-26 artifacts (or verify their external archive path).
2. **Complete `coupled_franka_plant.py`:**
   - Fix docstring (`semi-implicit Euler`), expose per-joint saturation flags and `qdd`, add conservative-energy diagnostic helper, and keep effective-vs-physical provenance explicit.
3. **Complete `live_actuator_telemetry.py`:**
   - Add `joint_names`, `velocity_targets_rad_s`, `units`, finite-value check flags, full per-field `availability`, deterministic serialization, and SHA-256 helper.
   - Keep strictly read-only; optionally wire behind a read-only flag without altering any controller/physics/safety behavior.
4. **Harden `calibrate_coupled_franka_plant.py`:**
   - Refit `C_diagonal_calibrated` inside each LOSO fold (remove in-sample advantage).
   - Export comparison CSV + dataset manifest with SHA-256 hashes + parameter bounds/condition-number audit.
5. **Expand `test_coupled_plant_and_telemetry.py`:**
   - Cover energy consistency, friction, joint limits, FK consistency, all telemetry fields, `NaN`/`Inf`/`None` handling, timestamp/step alignment, deterministic hashing, and calibration/replay compatibility.
6. **Run full `Research-003/tests` suite** and re-run `calibrate_coupled_franka_plant.py`.
7. **Write the remaining 5 Phase 1 reports** from freshly verified outputs, review `git diff`, then commit and push on `research/probe1-coupled-dynamics-telemetry`.
