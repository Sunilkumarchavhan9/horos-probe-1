# HOROS PROBE-1 — Phase 2.3AA Altitude-Hold & Precision Alignment Research

**Date:** 2026-12-29
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Baseline Episode:** `p16_nominal_approach_01` (`CONTACT_BLOCKED_INSERTION`, unchanged)
**Pinned Baseline Controller:** `franka_peginhole_controller.py` (`e6fe623991d75dbd87630bd0a3560fccd5a14315`, unchanged)
**Candidate Controller:** `probe1_controller_v2.0` (`franka_peginhole_controller_v2.py`)

## 1. Root-Cause Findings from `p16_nominal_approach_01`

### A. Altitude Droop (`0.19935 m → 0.03542 m`, `164 mm`)
- During `XY_APPROACH`, baseline Smoke-25 commands **`dx_ee = [dx_xy[0], dx_xy[1], 0.0]`** — **zero closed-loop Z feedback**.
- Coupled with `nullspace_posture_gain_s1 = 1.5`, DLS damping, and joint-space velocity/acceleration clipping integrated over `212` steps, vertical velocity drifted monotonically negative (`vz = -0.0067 → -0.1463 m/s` at step `180`) with no corrective Z command, driving the peg into the fixture top face at step `212`.

### B. Validity of the `496.8504 N` Peak Force
- Frame-by-frame inspection (`steps 210..213`):
  - `s=210`: `z = 0.03617 m`, `vz = -0.0989 m/s`, `|F| = 0.000 N`
  - `s=211`: `z = 0.03536 m`, `vz = -0.0008 m/s`, `|F| = 0.000 N`
  - `s=212`: `z = 0.03542 m`, `vz = +0.0118 m/s`, **`|F| = 496.850 N`** (`F_z = +496.850 N`)
  - `s=213`: `z = 0.03556 m`, `vz = +0.0160 m/s`, **`|F| = 0.000 N`**
- **Interpretation:** Real instantaneous PhysX rigid-body contact impulse (`1` control step, `dt = 0.002 s` substep) from a stiff articulated arm hitting a **kinematic** wall cuboid at `~0.10 m/s` — physically expected for a rigid impact spike, **not** a sustained crushing force.

### C. Radial Alignment & Square-Aperture Inner Wall Pin (`steps 266..275`)
- At `steps 269..274`, `dx` stayed **pinned at exact `-0.450 mm`** while `dy = -0.385..-0.394 mm` and `dz = -0.174..-0.184 mm` (`|F|` climbed `1.25 → 3.64 N`).
- Because the 4-wall USD hole fixture is a **square** aperture of half-width `0.450 mm` (corners at `0.636 mm`), the peg **briefly entered the square corner** (`dx = -0.450 mm`) while the controller's circular gate (`radial_err <= 0.2925 mm`) refused to descend (`rad = 0.598 mm > 0.2925 mm`), leaving it scraping along the `-X` inner wall until bouncing out.

## 2. Candidate Specification: `probe1_controller_v2.0`
- **Closed-loop altitude hold:** `dz_cmd = clip((kp_z * (z_target - z_tip) - kv_z * vz_tip) * dt_s, -z_step_limit_m, +z_step_limit_m)` with `z_approach = hole_z + 0.040 m` (`0.075 m`) and `z_fine_hover = hole_z + 0.008 m` (`0.043 m`).
- **Altitude safety lift:** if misaligned and `z_tip < hole_z + 0.004 m`, commands pure vertical lift (`dx = dy = 0, dz = +z_step_limit_m`).
- **Altitude error abort:** rejects with `altitude_tracking_error_exceeded` if `|z_target - z_tip| > 0.050 m` during coarse approach.
- **Strict insertion gate:** requires circular `radial_err <= 0.2925 mm`, lateral speed `<= 0.02 m/s`, valid contact sensor, and `z_tip <= z_fine_hover + 0.003 m`.
- **Bounded recovery:** `max_recovery_cycles = 5` (fails closed with `recovery_budget_exceeded`).
- **Unchanged safety:** official Franka joint position/velocity/acceleration limits enforced; zero bypasses.

## 3. Baseline vs. Candidate Offline Comparison (Synthetic Only)
| Test Scenario | Baseline Smoke-25 (`v1`) | Candidate (`v2.0`) |
|---|---|---|
| Droop during `XY_APPROACH` (`z = 0.060 m`, `rad = 31 mm`) | `dz_cmd = 0.000 m` (no hold) | `dz_cmd > 0.000 m` (active hold to `0.075 m`) |
| Misaligned (`0.5007 mm > 0.2925 mm`) at hover | blocked | blocked (`insertion_allowed = False`) |
| Aligned (`0.15 mm`) & settled at hover | allowed | allowed (`insertion_allowed = True`, `dz < 0`) |
| Low & misaligned (`z = 0.036 m`, `rad = 31 mm`) | continues XY motion | pure vertical `ALTITUDE_SAFETY_LIFT` |
| Repeated excessive force (`> 25 N`) | unbounded | fails closed at `max_recovery_cycles` |

*Note: Synthetic unit tests verify control logic only and do not establish live physical insertion performance.*

## 4. Proposed Future Controlled Comparison Protocol (Not Executed)
- Same Isaac Sim 5.1.0 / Isaac Lab 2.3.2 runtime, Modal L40S, `probe1_initial_state_contract_v1.0`, peg/hole geometry, `peg_mass_kg=0.35`, `static_friction=0.45`, `dynamic_friction=0.38`, `hole_offset_xy_m=[-0.0074, -0.01173]`, `seed=3402027`, 400 steps.
- Compare `e6fe623991d75dbd87630bd0a3560fccd5a14315` (existing `p16_nominal_approach_01`) vs `probe1_controller_v2.0` (new versioned episode ID) on:
  - Max Z tracking error during `XY_APPROACH`, minimum radial error, peak contact force, contact duration, max insertion depth, recovery cycle count, and insertion success rate.
