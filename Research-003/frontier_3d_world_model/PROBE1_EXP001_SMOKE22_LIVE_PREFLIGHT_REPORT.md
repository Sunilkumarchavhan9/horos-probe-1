# PROBE-1 EXP-001 — Smoke-22 Extended-Horizon Live Preflight Report

**Recommendation:** **`GO_FOR_OWNER_AUTHORIZATION`**  
*(Telemetry-only instrumentation and 400-step preflight; no Modal job launched, no live Isaac Sim, no training, and no Pilot-03 executed.)*

---

## 1. Repository Integrity

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation`
- **Base HEAD:** `aedf09a95d4cd5435eea40169fdbf31c7b6993e0` (Smoke-21 report)
- **Preserved Unrelated Working-Tree Changes:** `M Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE16B_CONTROL_BANDWIDTH_REPORT.md` (1 leading space on line 1) and untracked `Research-002/experiments/...` / `Research-003/experiments/...` directories.

---

## 2. Telemetry-Only Instrumentation Changes

**Zero controller behavior, gains, limits, or `q_ref` logic were changed.** Frozen HDF5 schema (`probe1_3d_benchmark_v0.1`) remains unchanged; per-frame live controller telemetry is now persisted atomically to a companion sidecar JSON file (`episodes/<episode_id>_telemetry.json`):

- **`Research-003/src/probe1_3d/franka_peginhole_controller.py`:** Added optional telemetry-only fields to `ControllerStepResult`:
  - `q_current[7]`, `q_target_minus_q_current[7]`
  - `filtered_peg_tip_velocity_xy_m_s` (`_vel_ema[:2]`)
  - `desired_xy_velocity_m_s` (`v_des`)
  - `prev_commanded_xy_velocity_m_s` (`v_base`)
  - `dz_hover_m`, `joint_acc_clipped`
  - Plus write-only telemetry caches `_last_v_des_xy` and `_last_v_base_xy` (cleared in `reset()` and never read by control math).
- **`Research-003/src/probe1_3d/trajectory_collector.py`:** Persisted all per-frame fields (`telemetry_source: "measured_live_controller_step"`) including `q_target[7]`, `peg_tip_velocity_m_s`, `xy_velocity_command_m_s`, `xy_acceleration_command_m_s2`, `controller_state`, `descent_gate_reason`, `clip_reasons`, `xy_position_error_m`, and `step_idx` atomically to `episodes/<episode_id>_telemetry.json` and recorded `telemetry_path` in `collection_manifest.json`.

---

## 3. Configuration Comparison (Smoke-20 vs. Smoke-22)

| Parameter | Smoke-20 | **Smoke-22** |
|---|---:|---:|
| Job ID | `phase043-modal-smoke-20` | **`phase043-modal-smoke-22`** |
| Episode horizon | `250` steps (`2.50 s`) | **`400` steps (`4.00 s`)** |
| Control / Obs frequency | `100 Hz` / `20 Hz` (`50` frames) | `100 Hz` / `20 Hz` (**`80` frames**) |
| `kp_xy_vel_s1` / `kv_xy_damp` | `7.5` / `0.35` | `7.5` / `0.35` (unchanged) |
| `nullspace_posture_gain_s1` | `1.5` | `1.5` (unchanged) |
| Sign-aware braking / `hover_max_lateral_speed_m_s` | `True` / `0.03 m/s` (`0.005` hyst) | `True` / `0.03 m/s` (`0.005` hyst, unchanged) |
| `xy_acceleration_limit_m_s2` / `xy_speed_limit_m_s` | `3.5 m/s²` / `0.22 m/s` | `3.5 m/s²` / `0.22 m/s` (unchanged) |
| `q_ref_lag_limit_rad` / `q_ref` damping | `±0.03 rad` / none | `±0.03 rad` / none (unchanged) |
| GPU / Containers / Retries | `1× L40S` / `1` / `0` | `1× L40S` / `1` / `0` |
| Pinned Image | `im-wL9XuJayzChwRHFFcTmd43` | `im-wL9XuJayzChwRHFFcTmd43` |
| Frozen GRU SHA-256 | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` | unchanged |

**Only behavioral configuration change:** `episode_steps: 250 -> 400`.

---

## 4. Test Results & Artifact Validation

- **Focused Suites (`test_smoke19_remediation.py`, `test_smoke18_forensic_reproduction.py`, `test_smoke22_telemetry.py`):** **`10 passed in 2.47s`** (exit code `0`)
  - Verifies all 400 telemetry frames present, finite, `q_target_minus_q_current == q_target - q_current`, reset cleanup, and frozen controller invariants unchanged.
- **Full `Research-003/tests` Suite (includes HDF5 schema & round-trip tests):** **`351 passed, 3 skipped in 18.45s`** (exit code `0`).
- **`git diff --check`:** clean (exit code `0`).

---

## 5. Shutdown Risk, Runtime & Billing Estimates (Dry-Run Verified)

- **Known Shutdown Risk:** In Smoke-20, HDF5 serialization completed (`t = 10.391 s`) **before** `simulation_shutdown` started (`t = 10.401 s`), `sim.stop()/simulation_app.close()` hit the `15.007 s` bounded shutdown timeout, and validation/manifest persistence subsequently passed (`returncode = 0`, `verification_status = PASS`). This same non-fatal bounded shutdown timeout may recur in Smoke-22.
- **Dry-Run (`phase043-modal-smoke-22`, no `--execute`):** `status=DRY_RUN_ONLY`, `episode_steps=400`, `gpu_provisioned=false`, `credits_spent=0.0`.
- **Runtime & Cost Estimate:** Typical runtime `~30–35 s` (`+1.5 s` simulated time over Smoke-20's `28.306 s`), typical metered cost `~$0.02–$0.05`. Warm-cached-image maximum under the `900 s` lifecycle deadline: **`$0.5852`**.
- **Billing Disclosure:** **`max_spend_usd=$5.00` is a client-side estimate guard only and is NOT a guaranteed hard Modal billing cap.**

---

## 6. Recommendation

**`GO_FOR_OWNER_AUTHORIZATION`** — Ready for separate explicit owner authorization before launching `phase043-modal-smoke-22` (`400` steps) with `--execute`. Stopped; no Modal job, live simulation, training, or Pilot-03 launched.
