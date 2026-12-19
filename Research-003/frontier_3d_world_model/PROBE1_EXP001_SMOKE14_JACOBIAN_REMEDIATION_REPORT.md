# PROBE-1 EXP-001 — Smoke-14 Offline Peg-Tip Jacobian Audit & Remediation Report

**Final Decision:** **`PASS_OFFLINE_JACOBIAN_VALIDATION`**  
*(Offline-only validation; no Modal jobs, GPU provisioning, Pilot-03, or model training executed.)*

---

## 1. Repository & Frozen Baseline

1. **Repository / Branch:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-exp001-smoke04-remediation`
2. **Base Commit:** `53e8ad5` (`7107464` code, `53e8ad5` Smoke-13 report)
3. **Frozen GRU Baseline Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged)
4. **Frozen Safety Thresholds:** Hole radius `10.45 mm`, Peg radius `10.00 mm`, Clearance `0.45 mm`, Coarse `4.00 mm`, Fine `0.2925 mm`, Hover `8.00 mm`, Hole entrance `0.035 m`, Recovery force `25 N` (all unchanged).

---

## 2. Smoke-13 HDF5 Availability, Integrity & Replay

- **HDF5 & Manifest:** `Research-003/experiments/phase043_modal_smoke_13_artifacts/phase043-modal-smoke-13/episodes/ep_pilot_0000.h5` (`50` frames @ `20 Hz`, `250` steps @ `100 Hz`, all tensors finite) and `collection_manifest.json` (`sha256 = d4ed891e801f1a34cc8e6e3dfdc2c7dbe12ee85de90ff7ec13165d0e3baf3444`, `verified = true`).
- **Frame-by-Frame Replay Findings:**
  - `compute_franka_7dof_fk_and_jacobian(q)` matched `observables/ee_pos_m` to **`0.0000 m`** across all frames.
  - Peg-tip local offset in `panda_hand` frame was **`(0.0000, 0.0000, 0.1634) m`** across all frames (`PegHandAttachmentSpec.offset_pos_m = (0, 0, 0.1334)` + `0.5 * peg_length_m = (0, 0, 0.0300)`).
  - **Jacobian Prediction Comparison on Smoke-13:**
    - `f=0`: `|J_link8 @ dq - v_tip_meas| = 0.0253 m/s` vs `|J_tip @ dq - v_tip_meas| = 0.0050 m/s` (`5x` reduction)
    - `f=29`: `0.0239 m/s` vs `0.0090 m/s`
    - `f=40`: `0.0114 m/s` vs `0.0004 m/s` (`28x` reduction)
  - **Root-Cause Hypotheses:** Confirmed **incorrect Jacobian reference point** (`panda_link8` instead of `peg_tip`) combined with wrist-rotation lever-arm coupling and joint PD lag (`q_err_max = 0.0325 rad`). Attachment transform, quaternion (`wxyz`), and joint ordering were verified correct.

---

## 3. Exact Peg Attachment Transform & Analytical Peg-Tip Jacobian

- **Transform:** `p_tip(q) = p_link8(q) + R_link8(q) @ (0.0, 0.0, 0.1634)` (configurable via `tip_offset_local_m`, passed from `scene_spec` in `trajectory_collector.py`).
- **Analytical Spatial Jacobian (`compute_franka_7dof_peg_tip_fk_and_jacobian`):**
  $$J_{\text{tip}, v}(q) = J_{\text{link8}, v}(q) - [r_{\text{world}}]_\times J_{\text{link8}, w}(q), \quad r_{\text{world}} = R_{\text{link8}}(q)\,(0, 0, 0.1634)^T$$
- **Central-Difference Numerical Oracle:** Verified across all 7 arm joints and 3 distinct joint configurations (`np.allclose(J_ana, J_num, atol=2e-4)` — `PASS`), and wrist-rotation lateral tip motion matched FK (`atol=2e-5`).
- **Controller Integration:** `FrankaPegInHoleController.compute_safe_action()` now uses `compute_franka_7dof_peg_tip_fk_and_jacobian()` exclusively when `jacobian is None`.

---

## 4. `SAFE_HOVER` Transition Audit

- Smoke-13 `20 Hz` telemetry showed `4.29 mm` at frame `30` (`100 Hz` step `154`) and `11.36 mm` at frame `31` (`step 159`). Between frames `30` and `31` (steps `155–158`), the `100 Hz` trajectory crossed `< 4.00 mm`, triggering `SAFE_HOVER`.
- Verified with exact boundary tests (`test_safe_hover_and_fine_alignment_exact_boundaries`): `4.29 mm` stays in `XY_APPROACH` (`dz = 0.0`), `3.99 mm` enters `SAFE_HOVER`, `0.30 mm` at hover stays in `FINE_ALIGNMENT`, and `0.20 mm` at hover with valid sensor opens `INSERTION`.

---

## 5. Verification Results & Limitations

- **Targeted Jacobian, Controller & Geometry Suites:** **`39 passed in 4.40s`**
- **Full Suite (`python -m pytest Research-003/tests -q`):** **`328 passed, 3 skipped`**
- **Synthetic Second-Order Plant (`tau_v = 60 ms`, NOT Isaac Sim physics):**
  - Nominal: `settled = True`, `settling_time_s = 1.35 s`, `final_xy_err_mm = 0.1399 mm`, `overshoot_mm = 8.5987 mm`, `direction_reversals = 1`, `peak_xy_speed_m_s = 0.22 m/s`, `peak_a_cmd_m_s2 = 3.5 m/s^2`, `0` safety-gate violations.
- **Remaining Limitations:** Live 7-DoF PhysX joint compliance and actuator lag under the corrected peg-tip Jacobian have not yet been observed in Isaac Sim.
- **Recommendation:** Ready for owner review before deciding on a single 250-step live diagnostic (`phase043-modal-smoke-14`).
