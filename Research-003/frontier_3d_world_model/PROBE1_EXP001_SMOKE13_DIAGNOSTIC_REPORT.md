# PROBE-1 EXP-001 — Smoke-13 Live Diagnostic Report (250 Steps)

**Conclusion:** **`PASS_SAFETY_GATE_AND_COARSE_HOVER / FAIL_Y_SETTLING`**  
*(Damped velocity-servo XY control eliminated the rapid 0.5s oscillation from Smoke-12 and converged monotonically from `159.66 mm` to `4.29 mm` (`SAFE_HOVER` visited) with `0.0 N` contact and `0` unauthorized insertions, but `Y` momentum + wrist-to-tip Jacobian lever arm carried the peg tip to `y = -129.8 mm` after frame 30.)*

---

## 1. Execution, Runtime & Cost

- **Job ID / FunctionCall ID:** `phase043-modal-smoke-13` / `fc-01MA58DG6QXHTQG3AZ3GJ2D0T8`
- **Branch / Commit:** `research/probe1-exp001-smoke04-remediation` at `7107464` (Image `im-wL9XuJayzChwRHFFcTmd43`)
- **Modal GPU & Runtime:** `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, `elapsed_seconds = 29.67`, `returncode = 0`, `timed_out = false`
- **Modal Billing (`modal billing summary --for 2026-12 --json`):** `metered_cost = $2.89361828`, `billed_cost = $0`

---

## 2. HDF5 Trajectory, Peg-Tip Alignment & Telemetry (`ep_pilot_0000.h5`)

- **Frames / Duration:** `50` observation frames (`20 Hz`), `250` control steps (`100 Hz`), `2.50 s`, `all_finite = True`, `operational_mode = [0]*49 + [4]`.
- **Controller Telemetry (`collection_manifest.json`):**
  - `controller_states_visited`: `["SAFE_HOVER", "TERMINAL", "XY_APPROACH"]`
  - `insertion_allowed_steps`: `0`
  - `final_controller_telemetry`: `peg_tip_velocity_m_s = [-0.072997, -0.072907, 0.004447]`, `q_ref_lag_max_rad = 0.024467`, `radial_alignment_error_m = 0.130407`
- **Peg-Tip Trajectory & Alignment:**
  - Frame `0`: `peg_tip = [0.3403, -0.0002, 0.2004]` m, `err_xy = 159.66 mm`
  - Frame `20`: `peg_tip = [0.4331, +0.0313, 0.1850]` m, `err_xy = 73.89 mm`
  - Frame `30`: `peg_tip = [0.4999, -0.0043, 0.1791]` m, `err_xy = 4.29 mm` (crossed `< 4.0 mm` into `SAFE_HOVER`)
  - Frame `40`: `peg_tip = [0.5341, -0.0829, 0.1760]` m, `err_xy = 89.68 mm`
  - Frame `49`: `peg_tip = [0.5121, -0.1298, 0.1767]` m, `err_xy = 130.41 mm`
  - `insertion_depth_m`: `-165.42 mm` to `-140.77 mm` (`0.0 N` filtered contact across all `50/50` frames).
- **Outcome:** `episode_outcome = FAILED`, `termination_reason = horizon_reached_no_insertion`.
- **Artifact Integrity & Shutdown:** `collection_manifest.json` (`5856` bytes) SHA-256 verified (`d4ed891e801f1a34cc8e6e3dfdc2c7dbe12ee85de90ff7ec13165d0e3baf3444`), `quality_report.passed = true`, bounded shutdown (`15.007s`) completed cleanly (`returncode = 0`).

---

## 3. Root Cause of Post-Hover Y Drift & Next Offline Fix

- **Root Cause:** `compute_franka_7dof_fk_and_jacobian()` computes the `panda_link8` positional Jacobian, not the peg-tip Jacobian (`0.1634 m` below `panda_hand`), so wrist rotations induce unmodeled lateral `Y` peg-tip velocity (`+31.3 mm -> -129.8 mm`), while `kp_xy_vel_s1 = 7.5 s^-1` with `kv_xy_damp = 0.35` did not sufficiently damp the resulting `Y` velocity.
- **Next Action:** Awaiting owner review before any offline Jacobian/damping adjustment or `Smoke-14`.
