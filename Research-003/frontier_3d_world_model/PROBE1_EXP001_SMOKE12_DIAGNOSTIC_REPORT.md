# PROBE-1 EXP-001 — Smoke-12 Live Diagnostic Report (250 Steps)

**Conclusion:** **`PASS_SAFETY_GATE / FAIL_XY_CONVERGENCE`**  
*(The geometry-gated safety controller prevented all outer-fixture collisions and misaligned descent: `0.0 N` contact across all 50 frames, `insertion_allowed_steps = 0`, peg remained safely above the hole. However, `XY_APPROACH` oscillated around `(0.500, 0.000)` due to underdamped gain + `_q_ref` lead, never settling below the `4.0 mm` coarse threshold.)*

---

## 1. Execution, Runtime & Cost

- **Job ID / FunctionCall ID:** `phase043-modal-smoke-12` / `fc-01MA572F8QME9SZPYBVQQ6AQ1Z`
- **Branch / Commit:** `research/probe1-exp001-smoke04-remediation` at `cabe93c` (controller `098d8db`)
- **Modal GPU & Image:** `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, CUDA `true`, Vulkan ICD `true`, Physics-only, Image `im-wL9XuJayzChwRHFFcTmd43`
- **Runtime & Exit:** `elapsed_seconds = 31.474`, `returncode = 0`, `timed_out = false`
- **Modal Billing (`modal billing summary --json`):** `metered_cost` changed from `$2.86361763` to `$2.89361828` (`+$0.03000065` provisional delta; `billed_cost = $0`, covered by credits)

---

## 2. HDF5 Trajectory, Peg-Tip Alignment & Contact Trace (`ep_pilot_0000.h5`)

- **Frames / Duration:** `50` observation frames (`20 Hz`), `250` control steps (`100 Hz`), `2.50 s`, all tensors finite (`all_finite = True`), `operational_mode` loaded (`[0]*49 + [4]`).
- **Controller Telemetry (`collection_manifest.json`):**
  - `controller_states_visited`: `["TERMINAL", "XY_APPROACH"]`
  - `insertion_allowed_steps`: `0`
  - `final_controller_telemetry`: `controller_state = "TERMINAL"`, `descent_gate_active = true`, `descent_gate_reason = "episode_terminal_step"`, `radial_alignment_error_m = 0.030601`
- **Peg-Tip Alignment & Height:**
  - Initial: `peg_tip = [0.3403, -0.0002, 0.2004]` m, `err_xy = 159.66 mm`
  - Closest approach: `err_xy = 11.90 mm` at frame `10` (`tip_x = 0.5050 m`), then overshot to `130.09 mm` (frame `22`), `171.45 mm` (frame `42`), and ended at `30.60 mm` (`peg_tip = [0.5125, 0.0279, 0.1060]` m).
  - `insertion_depth_m`: stayed between `-184.12 mm` and `-70.99 mm` (peg tip never descended into or outside the fixture).
- **Contact-Force Trace:** `|F| = 0.0 N` across all `50/50` frames (`free_air_contact_sanity.passed = true`, `violations = 0`).
- **Outcome:** `episode_outcome = FAILED`, `termination_reason = horizon_reached_no_insertion`.

---

## 3. Artifact Integrity & Shutdown

- `ep_pilot_0000.h5` opened cleanly; `collection_manifest.json` (`5281` bytes) SHA-256 verified (`f29e8681644ba365fa71b173110f81c38c0372ed7ddb79f21bae7df9322c1638`), `quality_report.passed = true`, `config_verifications[0].verified = true`.
- Bounded shutdown timed out cleanly at `15.006s` after `hdf5_serialization_complete` (`12.284s`); `manifest_creation_complete` & `process_complete` finished at `27.735s` with `returncode = 0`.

---

## 4. Root Cause of XY Oscillation & Next Offline Fix

- **Root Cause:** `XY_APPROACH` commands `dx_ee = clip((hole_xy - tip_xy) * 0.6, -0.005, 0.005)` (`0.50 m/s` max Cartesian speed, `60 s^-1` proportional gain) with no Cartesian velocity damping and a `±0.10 rad` `_q_ref` lead buffer, causing underdamped overshoot past `(0.500, 0.000)`.
- **Next Offline Fix (Awaiting Owner Review):** Damp `XY_APPROACH` / `FINE_ALIGNMENT` gains (e.g., `kp = 0.10`, `max_xy_step = 0.002 m`, velocity damping `-kd * ee_vel_xy`, and tighter `_q_ref` lag `±0.03 rad`) so XY converges monotonically without overshoot.
