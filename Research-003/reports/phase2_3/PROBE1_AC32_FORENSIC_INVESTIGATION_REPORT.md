# HOROS PROBE-1 — AC.32 Forensic Investigation Report

**Date:** 2027-01-01  
**Baseline Repository / Branch:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification`  
**Verified HEAD (unchanged):** `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Status:** `READY_FOR_OWNER_REVIEW` *(read-only forensics; zero live execution)*

## 1. AC.31 Evidence Preserved Unmodified
- **Modal job:** `phase23ac31-v21-contact-01` (`fc-01MB8CE3ZS2RP3Y0VTVRMYGRP9`, `task-3837`)
- **Runtime / Cost:** `55 s` (`~$0.0351 USD` est.), `NVIDIA L40S`, image `im-wL9XuJayzChwRHFFcTmd43`, `260/260` control steps, `1,300/1,300` physics substeps (`500 Hz`).
- **Artifact integrity:** `1,462,969 B` raw JSON (`probe1_p23p_single_episode_v1.1`), transferred via `modal_rpc_zlib_b64_v1` (`204,821 B` zlib). Both SHA-256 digests verified (`compressed_sha256 = 17202fb1cabcaea8f10e643f9e0873fa9ee407622a311faf348cdf7fe605fbd9`, `payload_sha256 = fa2500934dcb852013d8cf428cf57ff2b72f0af544589dc9a51069d00df2a120`).
- **Preserved files:** `PROBE1_AC31_CONTACT_DIAGNOSTIC_EXECUTION_REPORT.md` and `ac31_contact_diagnostic_payload.json` remain untouched.

## 2. Root Cause of Zero Contact in AC.31
Inspected `Research-003/src/probe1_3d/franka_peginhole_controller_v2_1.py` lines 250–457:
1. **Hover targets (lines 283–285):**
   - `z_approach = hz + self.approach_hover_clearance_m` = `0.035 + 0.040 = 0.075 m`.
   - `z_fine_hover = hz + self.fine_hover_clearance_m` = `0.035 + 0.008 = 0.043 m`.
   - `z_target = z_approach if not coarse_aligned else z_fine_hover`.
2. **Stage gating (lines 291–339):**
   - While `not coarse_aligned` (`radial_err > 0.004 m`), V2.1 executes `XY_APPROACH_ALTITUDE_HOLD` targeting `0.075 m`.
   - `contact` is entered **only** if `in_contact and not fine_aligned` (requires force `>= 0.5 N` already).
   - `insertion` (the **only** stage that commands negative `dz = -insertion_step_m = -0.0015 m`) requires **all four** conditions simultaneously:
     `fine_aligned` (`radial_err <= 0.0002925 m`), `lat_settled` (`<= 0.02 m/s`), `sensor_valid`, and `tip[2] <= z_fine_hover + 0.003` (`0.046 m`).
3. **Observed trajectory in AC.31:**
   - Stage counts: `{'approach': 210, 'alignment': 50}` — never entered `contact` or `insertion`.
   - At step `211`, `peg_tip_z` reached its minimum of `0.047703 m` (`12.7 mm` above the `z = 0.035 m` rim). Because `target_altitude_m` was `0.075 m`, `_compute_z_hold_delta()` actively pulled the peg **upward** to finish at `0.064364 m` (`29.4 mm` above the rim).
   - Result: `0 / 1,300` nonzero `500 Hz` force samples (`peak = 0.0 N`, `integral = 0.0 N*s`).

## 3. Verified Contact Sensor Semantics
Inspected `Research-003/src/probe1_3d/isaac_live_scene.py` lines 683–755:
- `extract_filtered_peg_wall_contact_force()` reads `ContactSensor.data.force_matrix_w`, shape `(N_env, N_body, 4, 3)`, `world` frame, units `N`.
- Filter order: `["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"]`.
- Aggregates strictly via `wall_forces.sum(axis=0)` to exclude `panda_hand`/`FixedJoint` coupling; never falls back to `net_forces_w`.
- AC.31 confirms the `500 Hz` `substep_contact_forces` pipeline captured `1,300 / 1,300` valid `AVAILABLE` records (`0` invalid, `0` missing, `0` frame/unit mismatches). However, response **under physical load** remains untested.

## 4. Historical Findings Status
- **Live FK vs Simulator agreement:** Resolved (`mean = 0.000000 m`, `max = 0.000001 m` in AC.31).
- **Orientation telemetry:** Valid (`260 / 260` finite samples, `0.000112`–`0.106401 rad`).
- **Historical `ep01` `496.850404 N` spike:** Still **unresolved** because no live contact occurred in AC.31. See `PROBE1_AC32_FORCE_TELEMETRY_ANALYSIS.md`.
- **Shutdown:** `SHUTDOWN_INCOMPLETE` (`15.007 s` timeout, `returncode = 1`) in AC.31; zero impact on captured frames or verified RPC bundle.

## 5. Engineering Decision
V1, V2, and V2.1 remain **unmodified**. AC.32 introduces an isolated diagnostic-only controller (`franka_contact_touch_diagnostic_ac32.py`) that performs a deterministic, bounded vertical touch toward `z = 0.035 m` with fail-closed force/telemetry/timestamp guards and safe retraction.
