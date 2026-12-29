# HOROS PROBE-1 — Phase 2.3AB Controller V2 Integration & Offline Qualification

**Date:** 2026-12-29
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Mode:** Offline integration & qualification only (zero live simulations, zero paid jobs)

## 1. Integration Architecture
- Explicit factory `build_controller_for_version(controller_version, *, peg_radius_m, hole_radius_m)` in `phase21_episode_collector.py`.
- Allowed explicit versions:
  - `probe1_controller_v1` → pinned `FrankaPegInHoleController` (`e6fe623991d75dbd87630bd0a3560fccd5a14315`, **unmodified**).
  - `probe1_controller_v2` → `FrankaPegInHoleControllerV2` (`probe1_controller_v2.0`).
- Zero implicit fallback; unknown versions raise `ValueError` immediately in `build_controller_for_version()`, `IsaacLabFrankaBackend.__init__()`, and `run_single_diagnostic_episode()`.
- Threaded through `phase23p_single_episode_collector.py` via `--controller-version` (default `probe1_controller_v1`).

## 2. Deterministic Synthetic Comparison (NOT Live Physics)
| Step / Scenario | `probe1_controller_v1` (baseline) | `probe1_controller_v2` (candidate) |
|---|---|---|
| Elevated home start (`z = 0.1994 m`) | `approach`, accepted | `approach`, accepted (no false droop abort) |
| Drooping approach (`z = 0.060 m`, `rad = 31 mm`) | `dz_cmd = 0.000 m` | `dz_cmd > 0.000 m` (active hold to `0.075 m`) |
| Misaligned hover (`0.500 mm`) | `insertion_allowed = False` | `insertion_allowed = False` |
| Aligned & settled hover (`0.150 mm`) | `insertion_allowed = True` | `insertion_allowed = True` |
| State isolation | unaffected by v2 recovery | independent recovery cycle counter |

## 3. Proposed Controlled Live A/B Experiment (Not Executed)
- **Arm A (baseline):** existing `p16_nominal_approach_01` (`probe1_controller_v1`, `peg_mass_kg=0.35`, `static_friction=0.45`, `dynamic_friction=0.38`, `hole_offset_xy_m=[-0.0074, -0.01173]`, `seed=3402027`).
- **Arm B (candidate):** identical simulator, initial state, geometry, mass/friction, timestep, control rate, and 400-step horizon using `--controller-version probe1_controller_v2` (dedicated new job ID / isolated output dir).
- **Primary metrics:** max Z error during `XY_APPROACH`, min radial error, peak filtered wall contact force, contact duration, max insertion depth, recovery count, and insertion success.
- **Estimated live cost (Arm B, warm L40S):** ~`1m–2m` (`~$0.04–$0.08`, 600s max deadline, warm max `$0.3901`, cold build est. `~$0.25`; estimate only, not a hard billing cap).
