# PROBE-1 EXP-001 — Smoke-23 Offline `q_ref` Phase-Lag Remediation Report

**Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** *(for a separate owner-reviewed live diagnostic preflight)*  
*(Offline engineering remediation only; no Modal jobs, live Isaac Sim, paid compute, training, or Pilot-03 executed. Episode horizon and safety thresholds unchanged.)*

---

## 1. Artifact Integrity & Provenance

- **Repository / Branch / Base Commit:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-exp001-smoke04-remediation` / `a1964b601108b2fe4e38d0669b3e3f7688deb1b7`
- **Verified Smoke-22 SHA-256 Hashes:**
  - `collection_manifest.json`: `ba9de85673207cecc95230134d839567dd5c10bd03e322988fe6fe4abe281a99`
  - `episodes/ep_pilot_0000.h5`: `334f78f023ce7ded82de1343aada6494f70d7888fe1376002c924a2e1ad0f05d`
  - `episodes/ep_pilot_0000_telemetry.json`: `d306a0f84aa980bc648b604fb428d74f39c03ee95da0ab56f33a7142eabdbf60` (`400/400` measured 100 Hz frames, all finite)

---

## 2. Confirmed `q_ref` Phase-Lag Mechanism (`J(q) @ (q_target - q_current)`)

Linearized Cartesian lead approximation from the directly measured 100 Hz Smoke-22 telemetry *(diagnostic approximation, distinct from nonlinear FK displacement)*:

| Step | `ey` (mm) | `vsim_y` (m/s) | `vc_y` (m/s) | **`(J * q_err)_y`** | `max |q_err|` | State |
|---:|---:|---:|---:|---:|---:|---|
| `240` | `-3.54` | `-0.0777` | **`+0.0000`** | **`-21.851 mm`** | `0.0273` | `SAFE_HOVER` |
| `245` | `+0.54` | `-0.0857` | `+0.0336` | **`-17.542 mm`** | `0.0222` | `SAFE_HOVER` |
| `250` | `+5.00` | `-0.0918` | `+0.0695` | **`-10.457 mm`** | `0.0170` | `XY_APPROACH` |
| `255` | `+9.72` | `-0.1015` | `+0.1077` | `-1.321 mm` | `0.0165` | `XY_APPROACH` |
| `290` | **`+32.85`** | `+0.0006` | `+0.1465` | **`+28.882 mm`** | `0.0316` | `XY_APPROACH` (Peak 1) |
| `336` | `+0.14` | `+0.1436` | **`+0.0000`** | **`+16.339 mm`** | `0.0175` | `SAFE_HOVER` |
| `345` | `-14.87` | **`+0.1862`** | `-0.1466` | `-8.112 mm` | `0.0163` | `XY_APPROACH` |
| `398` | **`-64.82`** | `-0.0036` | `-0.1460` | **`-28.127 mm`** | `0.0319` | `XY_APPROACH` (Peak 2) |

- **Root Cause:** Because `q_target` is integrated from `self._q_ref` (clamped at `±0.03 rad`), `q_ref - q_curr` acts as a `±29 mm` Cartesian spring memory. When `vc_y -> 0` at `s=240` and `s=336`, `q_ref` stays frozen `-21.9 mm` / `+16.3 mm` past the hole and takes ~`150 ms` to unwind, doubling overshoot amplitude on each pass (`+32.85 mm -> -64.82 mm`).
- **Nullspace Innocent:** `||J @ dq_null|| <= 3.2e-18 m` (orthogonal to peg-tip motion); wrist drift reduction preserved.

---

## 3. Minimal Mathematical Remediation (`franka_peginhole_controller.py`)

Added `q_ref_braking_decay: float = 0.80` applied **only** during verified Cartesian braking (`xy_damping_active` and `||vel_xy|| > 0.005` and `(dot(v_cmd, vel_xy) < 0.8 * ||vel_xy||² or ||v_cmd|| < 0.8 * ||vel_xy||)`):

```python
lag = lag * self.q_ref_braking_decay  # smooth exponential unwind; 0.80^3 = 0.512 in 30 ms
self._q_ref = q_curr_arr + np.clip(lag, -self.q_ref_lag_limit_rad, self.q_ref_lag_limit_rad)
```

- Continuous (no step discontinuity), inactive during normal acceleration, preserves `±0.03 rad` clamp, `3.5 m/s²` acceleration bound, joint limits, and `nullspace_posture_gain_s1 = 1.5`.

---

## 4. Four-Way Offline Comparison (7-DoF PD-Lag Plant, `400` steps)

*Synthetic 7-DoF PD-lag plant (`kp=18.0, kd=2.6`, lateral offset `q[0] += 0.09 rad` matching Smoke-22 `s=290`); NOT proof of live Isaac Sim performance.*

| Mode | `min_err` (mm) | `final_err` (mm) | Y Overshoot Peaks (mm) | Outcome |
|---|---:|---:|---|---|
| **A. Smoke-22 Baseline** | `5.019` | `24.383` | `-5.56 -> +8.86 -> -13.70 -> +22.46` | **Growing limit cycle (reproduces Smoke-22)** |
| **B. Braking-Aware `q_ref` Decay (`0.80`)** | **`0.149`** | **`3.400`** | **`-6.51 -> +2.65 -> -1.89`** | **Selected: decaying convergence, `< 0.2925 mm` hit** |
| C. Ratio-Clamped `q_ref` | `5.445` | `16.122` | `-5.55 -> +8.08 -> -12.94 -> +16.13` | Rejected: still growing + larger step jump (`0.0155` vs `0.0059 rad`) |
| D. Combined (B + C) | `0.151` | `3.857` | `-6.51 -> +2.66 -> -1.89` | No benefit over simpler Candidate B |

---

## 5. Safety Invariant Audit & Regression Results

- **New Tests:** [test_smoke23_qref_phase_lag.py](file:///c:/projects/horos-probe-1/Research-003/tests/test_smoke23_qref_phase_lag.py) (`3 passed`: decaying limit cycle, inactive during acceleration, frozen invariants).
- **Focused Smoke-18/19/22/23 Suites:** **`13 passed in 2.92s`** (exit code `0`).
- **Full `Research-003/tests` Suite:** **`354 passed, 3 skipped in 18.79s`** (exit code `0`).
- **`git diff --check`:** clean (exit code `0`).
- **Frozen Invariants Preserved Unchanged:** `kp_xy_vel_s1=7.5`, `kv_xy_damp=0.35`, `nullspace_posture_gain_s1=1.5`, sign-aware braking, `SAFE_HOVER 0.03 m/s` gate + `0.005 m/s` hysteresis, `3.5 m/s²` / `0.22 m/s` limits, `±0.03 rad` clamp, geometry, contact threshold `25 N`, insertion qualification logic, peg-tip Jacobian, and frozen GRU SHA-256 `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`.

---

## 6. Remaining Uncertainties & Recommendation

- **Uncertainties:** Live 7-DoF Isaac Sim / PhysX response under `q_ref_braking_decay=0.80` has not yet been tested physically; exact optimal decay factor (`0.75–0.85`) may differ slightly from the offline PD-lag plant.
- **Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** — Ready for a separate live preflight and owner review. Stopped; no Modal job, live Isaac Sim, training, or Pilot-03 launched.
