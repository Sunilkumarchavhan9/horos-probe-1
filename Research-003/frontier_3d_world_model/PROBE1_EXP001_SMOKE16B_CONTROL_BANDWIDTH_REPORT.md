# PROBE-1 EXP-001 — Smoke-16B Repository Reconciliation & Control Bandwidth Validation Report

**Recommendation:** **`GO_FOR_SMOKE17_OFFLINE_REVIEW`**  
*(Offline engineering validation only; no Modal jobs, GPU compute, Isaac Sim, Pilot-03, or model training executed.)*

---

## 1. Executive Summary

Smoke-16B reconciled the branch state between `9e67b34` and `HEAD` (`854fc32`), reproduced all three fine-alignment regression failures across four fixed-gain candidates (`Original`, `Rank-1`, `Mid-A`, `Mid-B`), and evaluated all four configurations across seven deterministic scenarios using the actual `FrankaPegInHoleController`. **Only `Original` (`kp_xy_vel_s1=7.5, kv_xy_damp=0.35`, combined with `nullspace_posture_gain_s1=1.5` in `854fc32`) passes all three repository regression tests and achieves sustained `>= 0.20 s` fine alignment (`<= 0.2925 mm`) across all seven scenarios.** Gain scheduling is therefore **not** warranted. The full `Research-003/tests` suite passes (`337 passed, 3 skipped`).

---

## 2. Exact Repository HEAD and Branch State

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation` (tracking `origin/research/probe1-exp001-smoke04-remediation`)
- **HEAD:** `854fc3272f3ed32ee6bbc6361bfa73a84c956d55` (`854fc32`)
- **Tracked Working Tree:** Clean (`git diff --stat` empty; untracked directories limited to `Research-002/experiments/...` and `Research-003/experiments/...`).
- **Recent History:**
  - `5b1e0ab` — Smoke-15 live diagnostic report
  - `796c01b` — Smoke-16 offline root-cause audit
  - `9e67b34` — Rank-1 implementation (`kp=4.0, kv=0.75`) + post-clamp `q_ref_lag_max`
  - `f218108` — Merge `main` into `research/probe1-exp001-smoke04-remediation`
  - `854fc32` — Restored `kp=7.5, kv=0.35`, added `nullspace_posture_gain_s1=1.5`, fixed `tip_offset_local_m` 3-tuple typing, and updated `test_smoke16_remediation.py`.

---

## 3. Repository Discrepancy Investigation

- **Source of Discrepancy:** Commit `9e67b34` lowered controller gains to `kp_xy_vel_s1=4.0, kv_xy_damp=0.75`, which reduced closed-loop steady-state bandwidth `kp / (1 + kv)` from `5.56 s^-1` to `2.29 s^-1` and broke 3 fine-alignment tests in CI (`research-003-tests`).
- **Resolution:** Commit `854fc32` (`9e67b34..HEAD`) was **not** a silent revert; it intentionally restored `kp_xy_vel_s1=7.5, kv_xy_damp=0.35` to recover fine-alignment convergence, retained the `q_ref_lag_max` post-clamp telemetry fix, added `(I - J^+ J)` nullspace posture regularization (`nullspace_posture_gain_s1=1.5`), and updated `test_smoke16_remediation.py` to match.

---

## 4. Baseline Test Results (on `854fc32`)

- **Full Suite (`$env:PYTHONPATH="Research-003/src"; python -m pytest Research-003/tests -q`):**
  - Exit code: `0`
  - Result: **`337 passed, 3 skipped in 33.28s`**
- **Focused Suites (`test_smoke11_controller_remediation.py`, `test_smoke12_xy_convergence.py`, `test_smoke14_pegtip_jacobian.py`, `test_smoke16_audit_and_remediation.py`, `test_smoke16_remediation.py`):**
  - Exit code: `0`
  - Result: **`37 passed in 5.00s`**

---

## 5. Experimental Methodology

- **Controller & Constraints (Verified from `franka_peginhole_controller.py`):**
  - `xy_speed_limit_m_s = 0.22 m/s` (scaled by `action_scale / 0.015`, i.e., `0.1467 m/s` at `action_scale=0.01`)
  - `xy_acceleration_limit_m_s2 = 3.5 m/s²`, `xy_step_limit_m = 0.0025 m`, `velocity_ema_alpha = 0.6`, `q_ref_lag_limit_rad = ±0.03 rad`
  - `coarse_alignment_threshold_m = 4.00 mm`, `fine_alignment_threshold_m = 0.2925 mm`
  - Analytical peg-tip Jacobian `compute_franka_7dof_peg_tip_fk_and_jacobian()` unchanged.
- **Plant & Metric Definitions (`250` steps @ `dt=0.01 s`, `tau_v=0.06 s`):**
  - `t_coarse_s`: first time `err <= 4.00 mm`.
  - `t_fine_s` / `fine_02s`: earliest time from which `err <= 0.2925 mm` holds continuously through `t=2.50 s` for `>= 20` steps (`0.20 s`).
  - `sat_s`: total duration with `||a_cmd|| >= 3.499 m/s²`.
  - `rev`: sign changes in projected approach velocity (`|v_proj| > 0.005 m/s`).

---

## 6. Four-Configuration Comparison Summary

| Configuration | `kp_xy_vel_s1` | `kv_xy_damp` | Effective `kp/(1+kv)` | Fine-Align Scenarios (`7` total) | 3 Regression Tests |
|---|---:|---:|---:|---:|---:|
| **Original** | `7.5` | `0.35` | `5.56 s^-1` | **`7 / 7`** (`fine_02s=True`) | **`3 / 3 PASS`** |
| **Rank-1** | `4.0` | `0.75` | `2.29 s^-1` | `1 / 7` | `0 / 3 PASS` |
| **Mid-A** | `5.0` | `0.55` | `3.23 s^-1` | `6 / 7` | `2 / 3 PASS` (`test_05` FAIL) |
| **Mid-B** | `6.0` | `0.60` | `3.75 s^-1` | `7 / 7` | `2 / 3 PASS` (`test_05` FAIL) |

---

## 7. Seven-Scenario Detailed Results

| Scenario | Config | Init (mm) | Min (mm) | Final (mm) | `t_coarse` (s) | `t_fine` (s) | `fine_02s` | Peak `v` (m/s) | Peak `a` (m/s²) | Sat (s) | Rev | Safety Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Nominal | Original | `159.40` | `0.000` | `0.000` | `1.30` | `1.62` | `True` | `0.1467` | `3.5` | `0.37` | `0` | `0` |
| 1. Nominal | Rank-1 | `159.40` | `0.988` | `0.988` | `1.93` | `None` | `False` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 1. Nominal | Mid-A | `159.40` | `0.146` | `0.146` | `1.59` | `2.31` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 1. Nominal | Mid-B | `159.40` | `0.053` | `0.053` | `1.50` | `2.11` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 2. Lateral `+80mm` | Original | `144.22` | `0.000` | `0.000` | `1.19` | `1.52` | `True` | `0.1467` | `3.5` | `0.37` | `0` | `0` |
| 2. Lateral `+80mm` | Rank-1 | `144.22` | `0.767` | `0.767` | `1.83` | `None` | `False` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 2. Lateral `+80mm` | Mid-A | `144.22` | `0.100` | `0.100` | `1.49` | `2.21` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 2. Lateral `+80mm` | Mid-B | `144.22` | `0.034` | `0.034` | `1.40` | `2.00` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 3. Diagonal `-90mm` | Original | `120.42` | `0.000` | `0.000` | `1.03` | `1.36` | `True` | `0.1467` | `3.5` | `0.37` | `0` | `0` |
| 3. Diagonal `-90mm` | Rank-1 | `120.42` | `0.516` | `0.516` | `1.66` | `None` | `False` | `0.1466` | `3.5` | `0.22` | `0` | `0` |
| 3. Diagonal `-90mm` | Mid-A | `120.42` | `0.055` | `0.055` | `1.33` | `2.05` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 3. Diagonal `-90mm` | Mid-B | `120.42` | `0.017` | `0.017` | `1.23` | `1.84` | `True` | `0.1467` | `3.5` | `0.22` | `0` | `0` |
| 4. Near-target `19mm` | Original | `19.21` | `0.000` | `0.000` | `0.32` | `0.66` | `True` | `0.0723` | `3.5` | `0.12` | `0` | `0` |
| 4. Near-target `19mm` | Rank-1 | `19.21` | `0.048` | `0.048` | `0.69` | `1.76` | `True` | `0.0383` | `3.5` | `0.05` | `0` | `0` |
| 4. Near-target `19mm` | Mid-A | `19.21` | `0.003` | `0.003` | `0.50` | `1.22` | `True` | `0.0503` | `3.5` | `0.08` | `0` | `0` |
| 4. Near-target `19mm` | Mid-B | `19.21` | `0.001` | `0.001` | `0.44` | `1.05` | `True` | `0.0565` | `3.5` | `0.09` | `0` | `0` |
| 5. Init `vy=+0.10` | Original | `159.40` | `0.000` | `0.000` | `1.34` | `1.67` | `True` | `0.1467` | `3.5` | `0.44` | `0` | `0` |
| 5. Init `vy=+0.10` | Rank-1 | `159.40` | `1.103` | `1.103` | `1.98` | `None` | `False` | `0.1467` | `3.5` | `0.30` | `0` | `0` |
| 5. Init `vy=+0.10` | Mid-A | `159.40` | `0.170` | `0.170` | `1.64` | `None` | `False` | `0.1467` | `3.5` | `0.30` | `0` | `0` |
| 5. Init `vy=+0.10` | Mid-B | `159.40` | `0.064` | `0.064` | `1.54` | `2.15` | `True` | `0.1467` | `3.5` | `0.30` | `0` | `0` |
| 6. Sensor noise | Original | `130.00` | `0.022` | `0.022` | `1.08` | `1.87` | `True` | `0.1466` | `3.5` | `0.38` | `0` | `0` |
| 6. Sensor noise | Rank-1 | `130.00` | `0.626` | `0.626` | `1.74` | `None` | `False` | `0.1465` | `3.5` | `0.22` | `0` | `0` |
| 6. Sensor noise | Mid-A | `130.00` | `0.079` | `0.079` | `1.39` | `2.15` | `True` | `0.1466` | `3.5` | `0.22` | `0` | `0` |
| 6. Sensor noise | Mid-B | `130.00` | `0.026` | `0.026` | `1.29` | `1.92` | `True` | `0.1466` | `3.5` | `0.26` | `0` | `0` |
| 7. Impulse `dy=+0.08` | Original | `89.44` | `0.000` | `0.000` | `0.81` | `1.42` | `True` | `0.1466` | `3.5` | `0.56` | `1` | `0` |
| 7. Impulse `dy=+0.08` | Rank-1 | `89.44` | `0.265` | `0.265` | `1.39` | `None` | `False` | `0.1422` | `3.5` | `0.37` | `0` | `0` |
| 7. Impulse `dy=+0.08` | Mid-A | `89.44` | `0.023` | `0.023` | `1.08` | `1.80` | `True` | `0.1461` | `3.5` | `0.38` | `0` | `0` |
| 7. Impulse `dy=+0.08` | Mid-B | `89.44` | `0.007` | `0.007` | `1.03` | `1.64` | `True` | `0.1464` | `3.5` | `0.39` | `0` | `0` |

---

## 8. Three Known Regression Test Results

| Configuration | `test_10_deterministic_250_step_sequence_aligns_before_descent` | `test_05_near_target_motion_settles_without_oscillation` | `test_synthetic_second_order_plant_sustained_settling_and_bounded_overshoot` |
|---|---|---|---|
| **Original (`7.5, 0.35`)** | **PASS** (`INSERTION` steps = `101`) | **PASS** (`err = 0.2640 mm < 0.2925 mm`) | **PASS** (`final = [0.1399, 0.1520, 0.1538] mm`) |
| **Rank-1 (`4.0, 0.75`)** | **FAIL** (`INSERTION` steps = `0`) | **FAIL** (`err = 0.8680 mm`) | **FAIL** (`final = [0.7698, 0.5001, 0.6996] mm`) |
| **Mid-A (`5.0, 0.55`)** | **PASS** (`INSERTION` steps = `32`) | **FAIL** (`err = 0.5794 mm`) | **PASS** (`final = [0.2371, 0.2304, 0.2360] mm`) |
| **Mid-B (`6.0, 0.60`)** | **PASS** (`INSERTION` steps = `56`) | **FAIL** (`err = 0.4647 mm`) | **PASS** (`final = [0.2222, 0.2236, 0.1793] mm`) |

---

## 9. Fixed-Gain vs. Gain-Scheduling Analysis

Because `Original` (`kp=7.5, kv=0.35`) satisfies **all three** existing regression tests and achieves sustained fine alignment (`fine_02s=True`) on **7/7** scenarios while `854fc32`'s nullspace posture regularization (`nullspace_posture_gain_s1=1.5`) directly targets the 7-DoF wrist/nullspace drift without altering XY bandwidth, **gain scheduling is not justified** under Section 6 criteria.

---

## 10. Worst-Case Performance

- **Overall Worst-Case Across Candidates:** `Rank-1` on Scenario `5. Init vy=+0.10` (`final_mm = 1.103 mm`, `fine_02s = False`).
- **Original (`7.5, 0.35`) Worst-Case:** Scenario `7. Impulse dy=+0.08` (`sat_s = 0.56 s`, `rev = 1` from the external impulse reversal, still settling to `0.000 mm` at `t_fine = 1.42 s` with `0` safety errors).

---

## 11. Safety and Integrity Verification

- Existing tests intact; **0** safety thresholds, fixture geometries, or insertion gates altered.
- Peg-tip Jacobian (`compute_franka_7dof_peg_tip_fk_and_jacobian`) wired in `compute_safe_action()`; `q_ref_lag_limit_rad = ±0.03 rad` enforced and post-clamp telemetry verified.
- Frozen GRU baseline SHA-256 unchanged: `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`.

---

## 12. Exact Code Changes

None made in Smoke-16B (`854fc32` already contains the validated `kp=7.5, kv=0.35, nullspace_posture_gain_s1=1.5`, post-clamp `q_ref_lag_max`, and 3-tuple `tip_offset_local_m` fix).

---

## 13. Full Test Output Summary

- `python -m pytest Research-003/tests -q`: **`337 passed, 3 skipped in 33.28s`** (exit code `0`)
- Focused Smoke-11/12/14/16 suites: **`37 passed in 5.00s`** (exit code `0`)
- `git diff --check`: clean (exit code `0`)

---

## 14. Limitations and Unverified Assumptions

- The 7-scenario comparison uses a 2nd-order lagged XY plant (`tau_v = 60 ms`), not live 7-DoF Isaac Sim PhysX dynamics.
- Live 7-DoF PhysX behavior of `nullspace_posture_gain_s1=1.5` (`854fc32`) has not yet been observed in Isaac Sim.

---

## 15. Final Recommendation

**`GO_FOR_SMOKE17_OFFLINE_REVIEW`** — Offline validation is complete and all 337 tests pass on `854fc32` (`kp=7.5, kv=0.35, nullspace_posture_gain_s1=1.5`). Proceed to formal Smoke-17 preflight & owner review before any live GPU execution.
