# PROBE-1 EXP-001 — Smoke-17 Preflight & Safety Audit Report

**Final Recommendation:** **`GO_FOR_OWNER_AUTHORIZATION`**  
*(Offline preflight and safety audit only; no Modal job launched, no Isaac Sim executed, no paid compute spent, no Pilot-03 or model training started.)*

---

## 1. Repository State and Exact HEAD

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation`
- **Base HEAD:** `e2c4ff0e6e9b7825509ed6899f482360fdd8c8a4` (`e2c4ff0`)
- **Prior Uncommitted Edit Observed (Preserved, Not Modified):** 1 leading space on line 1 of `Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE16B_CONTROL_BANDWIDTH_REPORT.md` (untracked `Research-002/experiments/...` and `Research-003/experiments/...` directories also untouched).

---

## 2. Smoke-16B Configuration Freeze

Verified directly from `Research-003/src/probe1_3d/franka_peginhole_controller.py`:

| Parameter | Frozen Value |
|---|---:|
| `kp_xy_vel_s1` | `7.5` |
| `kv_xy_damp` | `0.35` |
| `nullspace_posture_gain_s1` | `1.5` |
| `q_ref_lag_limit_rad` | `±0.03 rad` |
| `xy_speed_limit_m_s` | `0.22 m/s` (`0.1467 m/s` at `action_scale=0.01`) |
| `xy_acceleration_limit_m_s2` | `3.5 m/s²` |
| `xy_step_limit_m` | `0.0025 m` |
| `velocity_ema_alpha` | `0.6` |
| Peg-tip Jacobian | `compute_franka_7dof_peg_tip_fk_and_jacobian()` |
| Scene-spec peg-tip offset | `(0.0, 0.0, 0.1634) m` (wired from `scene_spec`) |
| Frozen GRU baseline SHA-256 | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` |

---

## 3. Nullspace Implementation Audit

Inspected `franka_peginhole_controller.py` lines 715–723:

- **Jacobian Dimensions & Frame:** `compute_dls_ik_step()` validates `J` is `(3, 7)` and finite before lines 715–723 execute; `J` is the world-frame peg-tip translational Jacobian.
- **Pseudoinverse & Projection:** Uses `np.linalg.pinv(J.astype(np.float64), rcond=1e-4)` and `N = I_7 - J^+ @ J`. Verified numerically (`test_nullspace_projector_orthogonality_and_idempotence`): symmetric (`||N - N^T|| < 1e-10`), idempotent (`||N^2 - N|| < 1e-10`), and `||J @ dq_null|| < 1e-12` across home and drifted configurations.
- **Near-Singular Stability:** SVD truncation (`rcond=1e-4`) prevents blow-up near singular configurations (`test_nullspace_near_singular_jacobian_stays_finite_and_bounded`). Note: `compute_dls_ik_step` uses DLS (`damping=0.05`) while `null_proj` uses truncated SVD (`rcond=1e-4`); both remain finite and bounded.
- **Limit & Safety-Gate Enforcement:** `dq_raw = dq_raw + dq_null` flows through the exact same acceleration limiter (`lines 729–735`), velocity limiter (`lines 738–742`), `q_ref` lag clamp `±0.03 rad` (`lines 745–751`), and joint position clip (`line 755`). Verified in `test_nullspace_cannot_bypass_joint_limits_or_lag_clamp` and `test_nullspace_disabled_on_terminal_and_preserves_insertion_gate` (`nullspace` disabled when `controller_state == "TERMINAL"`).
- **Important Observation:** When `dq_raw + dq_null` saturates the acceleration or velocity limiter, uniform direction-preserving scaling reduces the magnitude of the combined step (conservative/safe, may slightly slow Cartesian approach). Also, `(q_target - q_curr) / dt` includes any accumulated `±0.03 rad` PD lag while `dq_cmd` itself obeys `FRANKA_MAX_JOINT_VEL_RAD_S`.
- **Unverified Physically:** Live 7-DoF Isaac Sim / PhysX behavior under `nullspace_posture_gain_s1=1.5` has **not** yet been observed.

---

## 4. Full Execution-Path Audit

Traced `modal_sim_app.py` -> `trajectory_collector.py` -> `isaac_live_scene.py` -> `franka_peginhole_controller.py`:

1. **CLI & Container:** `modal_sim_app.py` layers current local `Research-003` onto pinned image `im-wL9XuJayzChwRHFFcTmd43` via `.add_local_dir(...)` with `max_containers=1`, `retries=0`, `single_use_containers=True`, `timeout=900 s`.
2. **Initialization:** `AppLauncher` -> Kit startup -> simulator imports -> `SimulationContext` -> `InteractiveScene` -> `sim.reset()` -> Franka body lookup.
3. **Control Loop (`100 Hz`, `dt=0.01 s`, `250` steps):** Reads filtered peg-wall contact (`validate_contact_and_wrench_outputs`), computes peg-tip pose/velocity from `scene_spec.peg.length_m`, calls `controller.compute_safe_action(...)` (`jacobian=None` -> `compute_franka_7dof_peg_tip_fk_and_jacobian` with `tip_offset_local_m` from `scene_spec`), applies `dq_null`, limiters, and `q_target` to Franka articulation.
4. **Termination & Persistence:** Evaluates outcome, verifies effective PhysX config, atomically writes `ep_pilot_0000.h5`, runs `15 s` bounded shutdown, validates episode, and writes `collection_manifest.json` + detached SHA-256 sidecar.

---

## 5. Safety-Gate Audit (Verified Directly From Source)

| Parameter | Verified Value | Source |
|---|---:|---|
| Hole radius | `10.45 mm` (`0.01045 m`) | `isaac_live_scene.py:76`, `franka_peginhole_controller.py:311` |
| Peg radius | `10.00 mm` (`0.010 m`) | `isaac_live_scene.py:57`, `franka_peginhole_controller.py:310` |
| Radial clearance | `0.45 mm` | Derived (`hole_radius_m - peg_radius_m`) |
| Coarse XY threshold | `4.00 mm` (`0.004 m`) | `franka_peginhole_controller.py:307` |
| Fine XY threshold | `0.2925 mm` (`0.45 mm * 0.65`) | `franka_peginhole_controller.py:312, 346` |
| Hover clearance | `8.00 mm` (`0.008 m`) | `franka_peginhole_controller.py:308` |
| Hole entrance `z` | `0.035 m` | `isaac_live_scene.py:77` |
| Excessive contact threshold | `25 N` | `franka_peginhole_controller.py:605` |

- **Contact Sensing:** `filter_prim_paths_expr` restricts `ContactSensorCfg` to the four explicit walls (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) in `isaac_live_scene.py:401-406, 485`; invalid/missing/NaN contact forces return `net_wall_force_n=None` (fail-closed).
- **Insertion & `SAFE_HOVER` Gates:** `INSERTION` requires `fine_aligned and sensor_valid and at_or_below_hover` (`franka_peginhole_controller.py:646`); high contact (`> 25 N`) forces `RECOVERY` (`line 605`); invalid sensors or non-finite states fail closed (`FAIL_CLOSED` / `rejected=True`).

---

## 6. Offline Regression Results

- **Full Suite (`$env:PYTHONPATH="Research-003/src"; python -m pytest Research-003/tests -q`):**
  - Exit code: `0`
  - Result: **`341 passed, 3 skipped in 16.54s`**
- **Focused Suites (`test_smoke11`, `test_smoke12`, `test_smoke14`, `test_smoke16_audit_and_remediation`, `test_smoke16_remediation`, `test_smoke17_nullspace_safety`):**
  - Exit code: `0`
  - Result: **`41 passed in 3.42s`**
- **New Targeted Tests:** `Research-003/tests/test_smoke17_nullspace_safety.py` (`4 passed`).
- **`git diff --check`:** Clean (exit code `0`).

---

## 7. Remaining Unverified Risks

1. Live 7-DoF Isaac Sim / PhysX compliance and actuator lag under `nullspace_posture_gain_s1=1.5` have not been tested physically.
2. Potential uniform acceleration-limiter slowdown when `dq_null` is large alongside `dq_raw`.
3. `15 s` bounded simulator shutdown timeout behavior (observed in prior smokes, non-fatal with `returncode=0`).
4. Client-side `max_spend_usd = $5.00` is an estimate guard only, **not** a hard Modal billing cap.

---

## 8. Proposed Live Diagnostic Configuration (`phase043-modal-smoke-17`)

- **Job ID / Kind:** `phase043-modal-smoke-17` / `phase043_smoke_collection`
- **Environments / Episodes:** `1` environment, `1` episode (`seed=3402026`, identical nominal Smoke-13/15 initial conditions, no perturbations)
- **Steps / Frequency:** `250` control steps (`100 Hz`, `2.50 s`), `50` observations (`20 Hz`)
- **Pinned Image / GPU:** `im-wL9XuJayzChwRHFFcTmd43` / `1× NVIDIA L40S` (`32768 MiB` RAM), `max_containers=1`, `retries=0`, `timeout=900 s`
- **Contact & Shutdown:** Filtered 4-wall peg contact sensor active; `15 s` bounded shutdown
- **Expected Artifacts:** `/vol/sim_outputs/datasets/phase043-modal-smoke-17/episodes/ep_pilot_0000.h5`, `collection_manifest.json`, `collection_manifest.manifest.json`, `collection_progress.json`, stdout/stderr logs
- **Explicit Stop Conditions:** Any safety violation, invalid/missing sensor data, non-finite tensor, manifest SHA-256 mismatch, timeout, or unexpected execution behavior — no automatic retry.

---

## 9. Compute Estimate (Dry-Run Verified)

Dry-run executed without `--execute`:
- `status = DRY_RUN_ONLY`, `gpu_provisioned = false`, `remote_image_built = false`, `credits_spent = 0.0`
- `estimated_runtime_compute_cost_usd = $0.5852` (warm cached image maximum under `900 s` deadline; typical ~30 s run metered cost `~$0.02–$0.05` based on Smoke-15).
- `configured_spend_estimate_limit_usd = $5.00` (estimate guard only, not a hard billing cap).

---

## 10. Final Recommendation

**`GO_FOR_OWNER_AUTHORIZATION`** — All offline safety, nullspace, Jacobian, dry-run, and regression checks pass (`341 passed, 3 skipped`). Awaiting explicit owner authorization before launching `phase043-modal-smoke-17` with `--execute`.
