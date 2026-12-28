# HOROS PROBE-1 — Phase 2.3M First Diagnostic Episode Readiness (`p16_nominal_approach_00`)

- **Status:** `PREPARATION_ONLY` (`EXECUTION_AUTHORIZED=0`, `TRAINING_PERMITTED=0`, `approve_remote_artifact_write=False`)
- **Live episodes collected:** `0`

## 1. Canonical Phase 1.6 Manifest Entry (Verified Read-Only)
- **Manifest:** `Research-003/reports/phase1_6/pilot_plan_manifest.json` (`100` total episodes, `plan_sha256 = e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`)
- **`episode_id`:** `p16_nominal_approach_00` (`config_id: cfg_nominal_approach_00_m250_mu30`)
- **`scenario_family`:** `nominal_approach`
- **`horizon_steps`:** `400` (`control_hz: 100`, `obs_hz: 20`, `decimation: 5`, `physics_dt_s: 0.002` → `500 Hz` physics, `80` obs frames)
- **`peg_mass_kg`:** `0.25`, **`static_friction`:** `0.3`, **`dynamic_friction`:** `0.25`
- **`hole_offset_xy_m`:** `[-0.00359, 0.0144]`, **`seed`:** `3402026`
- **`controller_commit`:** `e6fe623991d75dbd87630bd0a3560fccd5a14315`

## 2. Critical Controller Audit Finding
- `FrankaPegInHoleController` exposes **`compute_action`** (line 897) and **`compute_safe_action`** (line 454), **NOT** `compute_step`.
- `IsaacLabFrankaBackend.step_control()` currently checks `hasattr(self._controller, "compute_step")`, which would silently fall back to `self._last_q_target`!
- Added `verify_controller_entrypoint()` in `phase23m_single_episode_gate.py` to fail closed if neither real method exists. Wire `compute_action` (with exact Smoke-25 arguments) **before** executing the first live diagnostic episode.

## 3. Single-Episode Gate & Atomic Durability (`phase23m_single_episode_gate.py`)
- Enforces: exact single `episode_id`, SHA-256-verified manifest, exact `horizon_steps == 400`, `TRAINING_PERMITTED == 0`, duplicate-file overwrite refusal (`FileExistsError`), temp write + `flush()` + `os.fsync()` + checksum check + `os.replace()` + independent re-read verification (`episode_serialized`, `episode_validated`, `episode_persisted`, `episode_independently_readable`).
- Never runs batches, training, checkpoints, or remote volume commits automatically.

## 4. Modal vs. Brev Comparison
- **Modal L40S:** Proven live (`3` consecutive bit-for-bit reproducible runs, `~\$0.04`/diagnostic); requires explicit forced-exit accounting and explicit owner approval for remote volume commit when persisting an episode.
- **NVIDIA Brev:** **`BLOCKED_ON_WSL_NOT_INSTALLED`** on this Windows host; remains preferred long-term native-Linux option for graceful shutdown & RTX/RGB-D.

## 5. Remaining Risks Before First Live Episode
1. Wire `IsaacLabFrankaBackend.step_control()` to the real `FrankaPegInHoleController.compute_action()` signature + `(1, 7)` CUDA tensor + `arm_joint_ids` (Phase 2.3I pattern).
2. Decide whether the single diagnostic episode returns inline JSON or persists to `/vol/sim_outputs` with explicit `--approve-remote-artifact-write`.
3. Investigate initial `FRANKA_HOME_Q_RAD` reset vs. near-zero spawn (Phase 2.3J torque saturation audit showed `±12 Nm` forearm saturation at near-zero spawn).
