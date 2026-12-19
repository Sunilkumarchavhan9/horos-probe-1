# PROBE-1 EXP-001 — Smoke-15 Live Diagnostic Report (250 Steps)

**Conclusion:** **`PASS_JACOBIAN_RESIDUAL_AND_SAFETY_GATES / INCOMPLETE_XY_SETTLING_AT_250_STEPS`**  
*(The corrected analytical peg-tip Jacobian matched measured peg-tip velocity to `0.0000 m/s` mean/max residual across all `50/50` frames and eliminated the Smoke-13 `-129.8 mm` Y-axis divergence, with `0.0 N` contact and `0` unauthorized insertions, but `250` steps ended at `45.47 mm` XY error before crossing the `4.00 mm` `SAFE_HOVER` threshold.)*

---

## 1. Execution, Runtime & Modal Billing

- **Job ID / FunctionCall ID:** `phase043-modal-smoke-15` / `fc-01MA6CPH4CCTT88K5H8BDJVR8J`
- **Branch / Code-Under-Test Commit:** `research/probe1-exp001-smoke04-remediation` at `5424b2f` (Preflight report `0996222`, Image `im-wL9XuJayzChwRHFFcTmd43`)
- **Modal GPU & Runtime:** `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, `elapsed_seconds = 28.721`, `returncode = 0`, `timed_out = false`, `max_containers = 1`, `retries = 0`
- **Modal Billing (`modal billing summary --for 2026-12 --json`):**
  - `metered_cost = $2.91361844` (vs. `$2.89361828` recorded in Smoke-13; delta `+$0.0200` for this run)
  - `billed_cost = $0` (`credits = -$2.91000000`, `free_storage = -$0.00008251`, `network_egress_allowance = -$0.00353593`)

---

## 2. Artifact Integrity & Dataset Validation

- **Local Artifact Directory:** `Research-003/experiments/phase043_modal_smoke_15_artifacts/phase043-modal-smoke-15/`
- **`collection_manifest.json`:** `5829` bytes, `sha256 = 0aae525b963d157411b0d64b323346379b46206915f184561620a35bc91ad3ae`, `artifact_persistence.verification_status = PASS`, `quality_report.passed = true` (`10/10` quality checks true)
- **`episodes/ep_pilot_0000.h5`:** `sha256 = 6a3fa2b5d4f47a3a369a21c6210a3ce6d445c9e2b61992ae514e841ef4bd4d0e`, `50` frames (`20 Hz`, `0.05–2.50 s`), `250` control steps (`100 Hz`), `all_finite = True`
- **`validate_probe1_dataset.py --require-manifest`:** `manifest_audit.checked = true`, `sha256_verified = true`, `quality_passed = true`, `provenance_verified = true` (`split_audit` expectedly requires `>= 3` config_ids for train/val/test split vs. `1` smoke episode)
- **Bounded Shutdown:** `shutdown_duration_seconds = 15.007`, `shutdown_timed_out = true` (bounded cleanly before `episode_validation_start`; child exited `returncode = 0`)

---

## 3. Peg-Tip Jacobian Residuals & XY Convergence (`ep_pilot_0000.h5`)

- **Peg-Tip Velocity Residual (`||J_tip(q) @ dq - v_tip_meas||`):**
  - `mean = 0.0000 m/s`, `max = 0.0000 m/s` across all `50` frames
  - Compare old `panda_link8` Jacobian (`||J_link8(q) @ dq - v_tip_meas||`): `mean = 0.0206 m/s`, `max = 0.0548 m/s`
- **XY Convergence Metrics:**
  - `initial_xy_err_mm = 159.40 mm` (frame `0`: `tip = [0.3406, -0.0000, 0.2004] m`)
  - `min_xy_err_mm = 45.47 mm` at frame `49` (`tip = [0.4912, +0.0446, 0.1866] m`)
  - `final_xy_err_mm = 45.47 mm` (`radial_alignment_error_m = 0.045469`)
  - `peak_y_excursion_mm = 58.95 mm` (vs. `-129.8 mm` divergence in Smoke-13)
  - `max_abs_vy_m_s = 0.1464 m/s`
  - `frames_within_4mm = 0` (`sustained_s = 0.0 s`)
  - `y_direction_reversals = 3` (`|vy| > 0.005 m/s`)
  - `q_ref_lag_max_rad = 0.030699 rad`
- **Selected Frame Progression:**
  - `f=00`: `tip = [0.3406, -0.0000, 0.2004]`, `err = 159.40 mm`, `vy = +0.0153 m/s`, `res_tip = 0.0000`, `res_l8 = 0.0369`
  - `f=20`: `tip = [0.4176, +0.0072, 0.1959]`, `err = 82.74 mm`, `vy = -0.0703 m/s`, `res_tip = 0.0000`, `res_l8 = 0.0268`
  - `f=35`: `tip = [0.4839, +0.0578, 0.1920]`, `err = 60.00 mm`, `vy = +0.0086 m/s`, `res_tip = 0.0000`, `res_l8 = 0.0234`
  - `f=49`: `tip = [0.4912, +0.0446, 0.1866]`, `err = 45.47 mm`, `vy = -0.0126 m/s`, `res_tip = 0.0000`, `res_l8 = 0.0041`

---

## 4. Safety & Outcome Summary

- **Controller States Visited:** `["TERMINAL", "XY_APPROACH"]` (`operational_mode = [0]*49 + [4]`)
- **Insertion Authorization:** `insertion_allowed_steps = 0` (correctly blocked because `45.47 mm > 4.00 mm` coarse threshold and `0.2925 mm` fine threshold)
- **Contact Force:** `0.0 N` filtered peg-wall contact across all `50/50` frames (`0` false free-air readings, `0` outer-fixture collisions)
- **Episode Outcome:** `FAILED` / `horizon_reached_no_insertion`
- **Next Action:** Awaiting owner review (no additional paid jobs, retries, Pilot-03, or training launched).
