# HOROS PROBE-1 — Post-Smoke-26 Forensic Root-Cause & Ablation Report

**Baseline Commit:** `3aaf939eb90d8753079d406a4e0e558a21b89747` (controller code-under-test: `e6fe623`)  
**Decision:** **NO CONTROLLER PATCH MERGED** — Preserve accepted Smoke-25 controller (`e6fe623`).  
**Primary Finding:** Disabling or tightening `dot_cond` (`v2`/`v3`/`v4`/`v6`) **severely degrades** alignment (`final_xy` worsens `14.5×–16.6×` from `0.727 mm` to `10.59–12.06 mm`). The real root cause of Smoke-26's `9.93 mm` stall is **plant-to-sim mismatch and persistent J0/J6 `±0.030 rad` lag-clamp saturation in live Isaac Sim** (`261/400` steps saturated vs. only `16/400` on J0 and `0/400` on J6 in the offline `pd_lag` plant).

---

## 1. Artifact & Baseline Verification

| Item | Value | Verified |
| --- | --- | --- |
| `collection_manifest.json` SHA-256 | `eeed3f74f117002ef9adc26896ea00e5df50048aa9772f30c8ce9e20434010c8` | Sidecar match `True` |
| `episodes/ep_pilot_0000.h5` SHA-256 | `769bcdd2e9981d7ef497bf89ca2470298585a2366f765b1559ebf099c38cf203` | `80` finite frames |
| `episodes/ep_pilot_0000_telemetry.json` SHA-256 | `0d4c0248a541028f3285d4e07947f54a4ea1beca5cc355f09e58240de5f97983` | `400/400` finite samples |
| Frozen GRU `Probe1ModelConfig().config_sha256()` | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` | Unchanged |
| Original artifacts modified | **None** | Preserved |

---

## 2. Investigation A — Oblique Braking Analysis (Steps `103–130`)

### Frame-Level Findings (Measured 100 Hz Telemetry)
| Step | `r_err` (mm) | `x_err` (mm) | `y_err` (mm) | `vx_m, vy_m` (m/s) | `vx_c, vy_c` (m/s) | `ang(v_c, v_m)` | `dot/(v_m²)` | Decay | Reason | `J(q_t-q_c)_xy` (mm) |
| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | :---: | --- | --- |
| `98` | `42.39` | `+41.00` | `+10.80` | `0.135, 0.104` | `0.144, 0.026` | — | — | `OFF` | `outside_braking_zone` | `(+14.91, +19.20)` |
| `100` | `39.25` | `+38.30` | `+8.55` | `0.131, 0.116` | `0.146, 0.015` | `35.7°` | `0.680` | `OFF` | `outside_braking_zone` | `(+14.95, +17.54)` |
| `102` | `36.21` | `+35.69` | `+6.09` | `0.127, 0.125` | `0.147, 0.002` | `43.9°` | `0.592` | `OFF` | `outside_braking_zone` | `(+15.09, +15.40)` |
| `103` | `34.74` | `+34.41` | `+4.79` | `0.130, 0.134` | `0.147, 0.000` | `46.0°` | `0.544` | **`ON`** | `near_target_braking_mag` | `(+12.43, +11.37)` |
| `104` | `33.37` | `+33.19` | `+3.45` | `0.118, 0.134` | `0.146, 0.000` | `48.6°` | `0.539` | **`ON`** | `near_target_braking_dot` | `(+10.35, +8.09)` |
| `106` | `30.97` | `+30.96` | `+0.62` | `0.103, 0.144` | `0.143, 0.000` | `54.5°` | `0.468` | **`ON`** | `near_target_braking_mag` | `(+7.51, +3.21)` |
| `107` | `29.98` | `+29.97` | `-0.86` | `0.098, 0.151` | `0.141, -0.035` | — | — | **`ON`** | `near_target_braking_dot` | `(+6.57, +1.07)` |
| `110` | `27.99` | `+27.46` | `-5.38` | `0.071, 0.149` | `0.130, -0.067` | `91.8°` | `-0.029` | **`ON`** | `near_target_braking_dot` | `(+4.93, -3.85)` |
| `115` | `27.89` | `+24.88` | `-12.62` | `0.035, 0.137` | `0.113, -0.094` | `115.4°` | `-0.443` | **`ON`** | `near_target_braking_dot` | `(+4.23, -8.01)` |
| `120` | `30.11` | `+24.08` | `-18.06` | `0.005, 0.080` | `0.107, -0.101` | `130.0°` | `-1.176` | **`ON`** | `near_target_braking_dot` | `(+4.61, -8.74)` |
| `125` | `32.55` | `+24.19` | `-21.79` | — | — | `142.1°` | `-1.815` | **`ON`** | `near_target_braking_dot` | `(..., -8.23)` |
| `130` | `34.99` | `+24.70` | `-24.78` | `-0.011, 0.049` | `0.099, -0.108` | `149.7°` | `-2.531` | **`ON`** | `near_target_braking_dot` | `(+5.24, -7.85)` |
| `131` | `35.45` | `+24.82` | `-25.32` | `-0.013, 0.054` | `0.099, -0.109` | — | — | `OFF` | `outside_braking_zone` | `(+6.33, -9.46)` |
| `135` | `37.52` | `+25.16` | `-27.84` | `-0.003, 0.075` | `0.093, -0.114` | `142.9°` | `-1.564` | `OFF` | `outside_braking_zone` | `(+10.47, -16.37)` |

### Causal Verdict on Investigation A
- **Did decay *initiate* the Y deflection? NO.** The peg entered `r <= 35 mm` at step `103` already traveling obliquely at `vy_m = +0.134 m/s` with `J(q_t - q_c)_y = +15.40 mm` (step `102`, decay `OFF`). `steps_where_vcmd_y_opposes_y_err = []` (commanded Y velocity always pointed toward the hole).
- **Did decay *help* initially? YES (steps `103–107`).** It bled stale `+Y` lead down from `+15.40 mm -> +1.07 mm`.
- **Did decay *prolong* the Y overshoot after crossing `y = 0`? YES (steps `108–130`).** Because `dot_cond` triggered at `ang(v_c, v_m) > 90°`, it attenuated the newly commanded restoring `-Y` lead (`-7.85 mm` at step `130` vs. `-16.37 mm` 5 steps after leaving `35 mm`).
- **Crucial caveat from ablations:** Simply turning `dot_cond` off makes closed-loop convergence **much worse** (`final_xy: 0.727 -> 10.588 mm`), because `dot_cond` is needed to damp overshoot during reversals!

---

## 3. Investigation B — Low-Speed `J0` / `J6` Lag Saturation (`±0.030 rad` Clamp)

![Smoke-26 q_ref Tracking Lag](post_smoke26_qref_lag.svg)

| Metric | `J0` (Base Yaw) | `J2` | `J6` (Wrist Roll) |
| --- | ---: | ---: | ---: |
| Total steps saturated at `±0.030 rad` (`0–399`) | **`261 / 400`** | `133 / 400` | **`261 / 400`** |
| `low_speed` steps saturated (`||v_m|| <= 0.005 m/s`) | **`90 / 90`** | `0 / 90` | **`90 / 90`** |
| `q_target - q_current` at step `399` | `-0.030000 rad` | `-0.027131 rad` | `+0.030000 rad` |
| `J[:, j]_xy` lever arm at step `399` (mm/rad) | `[-9.93, +499.90]` | `[-9.00, +484.10]` | `[0.00, 0.00]` |
| Live movement over final `1.00 s` (`300 -> 399`) | `dq0 = +0.001209 rad` | — | `dq6 = -0.026545 rad` |

### Key Causal Finding on Investigation B
- **The controller IS commanding toward the hole during the entire stall:** At step `360` (`y_err = -10.65 mm`, `|v_m| = 0.0008 m/s`), the Jacobian-projected joint-reference lead `J(q_t - q_c)` is **`(+11.19, -27.83) mm`** — strongly pulling `-Y` toward the hole!
- **Why live PhysX stalled despite `27.83 mm` of virtual spring deflection:**
  - `q0` stayed nearly frozen (`+0.0590 -> +0.0602 rad`, `dq0 = +0.001209 rad` over `1.0 s`) while `qt0` was `-0.0300 rad` *below* it (`-15.0 mm` Y pull from J0 alone).
  - `q6` (purely in the XY nullspace, `J[:, 6]_xy = [0, 0]`) actually moved **`-0.026545 rad` *away* from `q_target`** (`+0.0315 rad` *above* it) during the same `1.0 s`.
  - **Neither behavior occurs in the offline `pd_lag` plant** (`tau = 18*(qt-q) - 2.6*dq`), where `J0` saturates for only `16/400` steps and `J6` for **`0/400`** steps!
- **Conclusion:** Low-speed `q_ref` unwinding (`v5`) does **not** fix a static-deflection stall where the robot already needs *more* restoring torque/lead to overcome live joint damping/friction/nullspace coupling.

---

## 4. Investigation C — Controlled Offline Ablations (Closed-Loop Counterfactual Plants)

![Post-Smoke-26 Ablation XY Error](post_smoke26_ablation_xy_error.svg)

All 6 variants ran identically (`q[0] += 0.09`, `400` steps, `dt = 0.01 s`, `4` substeps, seed `3402026`, identical gains/clamps/safety limits). **Bit-identical reproducibility across repeated runs: `True`.**

### Plant 1: Standard 7-DoF `pd_lag` (Repository Baseline from `test_smoke25_gated_qref_decay.py`)
| Variant | Min XY (mm) | Final XY (mm) | Tail-20 Max (mm) | Peak `|Y|` (mm) | Y Rev | Decay Steps | Far-Field | Acc Clips | `J0` Sat | `J6` Sat | `SAFE_HOVER` | Fine Steps (`<0.2925`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v1_smoke25_baseline`** | **`0.142`** | **`0.727`** | `3.965` | `30.51` | **`4`** | `163` | `0` | `28` | `16` | `0` | `77` | **`2`** |
| `v2_dot_disabled` | `1.279` | `10.588` | `11.025` | `30.51` | `6` | `61` | `0` | `33` | `16` | `0` | `97` | `0` |
| `v3_mag_only` | `1.279` | `10.588` | `11.025` | `30.51` | `6` | `61` | `0` | `33` | `16` | `0` | `97` | `0` |
| `v4_oblique_braking` | `1.089` | `12.059` | `12.059` | `30.51` | `6` | `70` | `0` | `33` | `16` | `0` | `99` | `0` |
| `v5_low_speed_unwind` | `0.155` | `2.629` | **`3.716`** | `30.51` | `4` | `184` | `0` | **`12`** | `16` | `0` | `92` | `2` |
| `v6_combined` | `1.089` | `10.782` | `10.782` | `30.51` | `6` | `77` | `0` | `33` | `16` | `0` | `103` | `0` |

### Plant 2: `pd_lag_friction` (Stress Test with Static Deadzone on J0/J6)
| Variant | Min XY (mm) | Final XY (mm) | Tail-20 Max (mm) | Peak `|Y|` (mm) | Y Rev | Decay Steps | Far-Field | Acc Clips | `J0` Sat | `J6` Sat | `SAFE_HOVER` | Fine Steps (`<0.2925`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_smoke25_baseline` | `1.740` | **`2.466`** | `4.404` | `30.95` | `1` | `161` | `0` | `26` | `41` | `0` | `72` | `0` |
| `v2_dot_disabled` | `1.200` | `6.432` | `6.432` | `30.95` | `1` | `79` | `0` | `47` | `41` | `0` | `133` | `0` |
| `v3_mag_only` | `1.200` | `6.432` | `6.432` | `30.95` | `1` | `79` | `0` | `47` | `41` | `0` | `133` | `0` |
| `v4_oblique_braking` | `1.213` | `5.269` | `5.269` | `30.95` | `1` | `87` | `0` | `42` | `41` | `0` | `136` | `0` |
| `v5_low_speed_unwind` | `1.767` | `3.062` | **`4.335`** | `30.95` | `1` | `186` | `0` | `25` | `41` | `0` | `73` | `0` |
| `v6_combined` | `1.290` | `7.826` | `7.826` | `30.95` | `1` | `104` | `0` | `39` | `41` | `0` | `137` | `0` |

### Acceptance Check
- **Does ANY candidate meet sustained, reproducible `< 0.2925 mm` convergence across both plants?** **NO.** Only `v1` and `v5` transiently cross `0.2925 mm` (`2` steps on `pd_lag`, `0` steps on `pd_lag_friction`), and `tail_20_max` stays `>= 3.716 mm`.
- **Comparison vs. Live History:** Smoke-22 (`0.559 mm min / 65.074 mm final`), Smoke-24 (`31.336 mm / 31.336 mm`, `215` far-field), Smoke-26 (`9.532 mm / 9.930 mm`, `0` far-field, `0` clips).

---

## 5. Offline Test Verification

| Suite | Result |
| --- | --- |
| Focused (`test_smoke23_qref_phase_lag.py`, `test_smoke24_preflight.py`, `test_smoke25_gated_qref_decay.py`) | **`10 passed in 5.14s`** |
| Full `Research-003/tests` | **`361 passed, 3 skipped in 28.95s`** |
| Accepted controller (`franka_peginhole_controller.py`) | **Untouched** (baseline `e6fe623` preserved) |
| Frozen GRU baseline (`Probe1ModelConfig().config_sha256()`) | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged) |

---

## 6. Recommended Action & Next Engineering Milestone

1. **Do NOT replace the accepted Smoke-25 controller (`e6fe623`).** None of `v2–v6` beat `v1` in final XY error on either plant, and we must not push an unvalidated speculative controller change.
2. **Next single engineering milestone (offline, `$0.00`):**
   **Identify and fit the real Isaac Sim joint-drive model (`stiffness`, `damping`, `armature`, `effort_limit`, static torque bias/friction, and `J0`/`J6` coupling)** directly from the preserved Smoke-22, Smoke-24, and Smoke-26 100 Hz telemetry (`q_current`, `q_target`, `peg_tip_velocity`). Also audit the live `isaac_live_scene.py` Franka `Actuator` config (`stiffness`/`damping`/`effort_limit`/`gravity`). Only once the offline plant reproduces Smoke-26's real `261`-step J0/J6 saturation and `9.93 mm` stall should a targeted controller/drive fix be implemented and proposed for owner review.
