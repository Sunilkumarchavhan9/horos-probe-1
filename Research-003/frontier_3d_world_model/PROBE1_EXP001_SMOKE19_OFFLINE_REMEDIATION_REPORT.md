# PROBE-1 EXP-001 — Smoke-19 Offline Remediation Report

**Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** *(for a separate owner-reviewed Smoke-20 live diagnostic preflight)*  
*(Offline remediation and validation only; no Modal jobs, live simulation, paid compute, training, or Pilot-03 executed.)*

---

## 1. Exact Root-Cause Reconciliation (`f=34..48`)

Replaying `ep_pilot_0000.h5` from Smoke-17 (`63410b2c9760c182adfed23756d0bd7990ca07e1`) confirmed **why** `v_cmd_y` climbed from `+0.0956` to `+0.1467 m/s` despite strongly negative `v_des_y`:

| `f` | `ey` (mm) | `vel_ema_y` | `v_des_y` | `a_raw_y` | `a_cmd_y` | `vel_ema_y + a*dt` | `v_cmd_y` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `34` | `+0.97` | `+0.1189` | `-0.0343` | `-15.32` | `-2.326` | `+0.0956` | `+0.0956` |
| `35` | `-6.85` | `+0.1505` | `-0.1040` | `-25.45` | `-2.795` | `+0.1225` | `+0.1225` |
| `36` | `-16.15` | `+0.1772` | `-0.1232` | `-30.04` | `-3.105` | `+0.1461` | `+0.1355` |
| `39` | `-48.04` | `+0.2180` | `-0.1415` | `-35.95` | `-3.478` | `+0.1832` | `+0.1467` |
| `48` | `-122.77` | `+0.0881` | `-0.1460` | `-23.41` | `-3.429` | `+0.0538` | `+0.0538` |

Because `_compute_damped_xy_command()` had **no previous command state** and anchored the acceleration limiter to **measured `vel_ema_y`** (`v_cmd = vel_xy + a_cmd * dt_s`), rising measured velocity (`+0.1189 -> +0.2180 m/s`) dragged `v_cmd_y` **upward** (`+0.0956 -> +0.1467 m/s`) for **15/15 frames (`f=34..48`)**, commanding motion **away** from the hole.

---

## 2. Minimal Code Changes (`franka_peginhole_controller.py`)

1. **Sign-Aware Braking (`enable_sign_aware_braking: bool = True`):**
   - Tracks `self._prev_v_cmd_xy` (cleared in `reset()`) and anchors `a_cmd = (v_des - v_base) / dt_s` to `self._prev_v_cmd_xy` so `||a_cmd|| <= 3.5 m/s²` is strictly preserved with **no instantaneous command reset**.
   - Prevents bounded braking from flipping sign away from `pos_err_xy` or increasing magnitude away from the target, and zeros sub-`1e-4` command noise near target.
2. **`SAFE_HOVER` Lateral-Speed Gate (`hover_max_lateral_speed_m_s: Optional[float] = 0.03`):**
   - Provisional `0.03 m/s` threshold with `0.005 m/s` hysteresis (`_hover_descending` cleared in `reset()`): vertical descent `dz_hover` engages only once `||vel_xy|| <= 0.03 m/s` (holds until `> 0.035 m/s` to avoid chatter).
   - Rationale: prevents the `3.1×` `|dq_cart|` step discontinuity observed at `f=34` while the peg tip is still sweeping laterally across the hole at `0.14 m/s`.

---

## 3. Four-Way Configuration Comparison

### A. Smoke-17 HDF5 Replay (`f=34..48`)

| Config | `f34_dz` (m) | Positive `v_cmd_y` frames (`34..48`) | `f34..f40` `v_cmd_y` (m/s) | `f48` `v_cmd_y` |
|---|---:|---:|---|---:|
| Baseline | `-0.0027` | `15/15` | `[+0.0956, +0.1225, +0.1355, +0.1418, +0.1457, +0.1467, +0.1452]` | `+0.0538` |
| Braking-only | `-0.0027` | **`2/15`** | `[+0.0333, +0.0033, -0.0295, -0.0639, -0.0989, -0.1324, -0.1441]` | **`-0.1460`** |
| Hover-gate-only | **`+0.0000`** | `15/15` | `[+0.0956, +0.1225, +0.1355, +0.1418, +0.1457, +0.1467, +0.1452]` | `+0.0538` |
| **Combined** | **`+0.0000`** | **`2/15`** | **`[+0.0333, +0.0033, -0.0295, -0.0639, -0.0989, -0.1324, -0.1441]`** | **`-0.1460`** |

### B. Synthetic 2nd-Order Plant (`init=[0.3406, 0]`, `vy0=+0.10 m/s`, `250` steps)

| Config | Final Error (mm) | Min Error (mm) | Peak Y (mm) | Accel Sat (s) | Hover Descent Steps |
|---|---:|---:|---:|---:|---:|
| Baseline | `0.0004` | `0.0004` | `15.03` | `0.44` | `115` |
| Braking-only | `0.0177` | `0.0177` | **`6.10`** (`2.46×` lower) | **`0.05`** (`8.8×` lower) | `124` |
| Hover-gate-only | `0.0004` | `0.0004` | `15.03` | `0.44` | `113` |
| **Combined** | **`0.0177`** | **`0.0177`** | **`6.10`** (`2.46×` lower) | **`0.05`** (`8.8×` lower) | `123` |

---

## 4. Regression & Safety Invariant Audit

- **New Unit Tests:** `Research-003/tests/test_smoke19_remediation.py` (**`5 passed in 2.30s`**) covering positive-vel/negative-error braking, negative-vel/positive-error braking, zero-approach without sign chatter, `SAFE_HOVER` lateral-speed gate + hysteresis, and combined 2nd-order convergence (`< 0.2925 mm`).
- **Full `Research-003/tests` Suite:** **`349 passed, 3 skipped in 18.58s`** (exit code `0`, `0` failures, `0` weakened/deleted tests).
- **`git diff --check`:** clean (exit code `0`).
- **Preserved Invariants (Unchanged):**
  - Hole radius `10.45 mm`, Peg radius `10.00 mm`, Clearance `0.45 mm`, Coarse `4.00 mm`, Fine `0.2925 mm`, Hover `8.00 mm`, Hole entrance `0.035 m`, Excessive contact `25 N`
  - `xy_speed_limit_m_s = 0.22 m/s`, `xy_acceleration_limit_m_s2 = 3.5 m/s²`, `q_ref_lag_limit_rad = ±0.03 rad`
  - `kp_xy_vel_s1 = 7.5`, `kv_xy_damp = 0.35`, `nullspace_posture_gain_s1 = 1.5`
  - Peg-tip Jacobian `compute_franka_7dof_peg_tip_fk_and_jacobian()` and insertion qualification logic
  - Frozen GRU baseline SHA-256: `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`

---

## 5. Remaining Risks & Recommendation

- **Remaining Risks:** Live 7-DoF PhysX braking distance and `hover_max_lateral_speed_m_s = 0.03 m/s` (provisional) have not yet been verified in Isaac Sim; `self._prev_v_cmd_xy` can lag measured velocity during strong external physical impulses (bounded safely by `3.5 m/s²` acceleration ramp).
- **Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** — Proceed to owner review and separate preflight for a single bounded live diagnostic when ready. Stopped; no live jobs launched.
