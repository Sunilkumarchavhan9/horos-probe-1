# HOROS PROBE-1 — Phase 2.3AC.9 Safety Threshold Derivation

**Date:** 2026-12-29 | **Mode:** OFFLINE ONLY (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`)
**Base HEAD:** `b489a93818f15b5e3016c051eb1a00f4969c97a6` | **Controller:** `probe1_controller_v2_1` (`e8a9d5eb...`)
**Approval status:** All three proposed thresholds remain **`REQUIRES_OWNER_APPROVAL`**.

## 1. Proposed Thresholds Summary

| Threshold | Proposed Value | Unit | Derivation Basis | Status |
|---|---:|---|---|---|
| `min_required_insertion_depth_m` | **`0.0175`** | m (`17.5 mm`) | `0.5 × HoleFixtureSpec.hole_depth_m` (`0.035 m`) | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_contact_force_n` | **`25.0`** (impulse ceiling proposal: **`50.0`**) | N | Controller `excessive_force_threshold_n` (`25.0 N`); `2.56×` above `ep01` `p95` (`9.77 N`) | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_altitude_error_m` | **`0.050`** | m (`50.0 mm`) | Existing `v2.1` `altitude_error_abort_m` (`0.050 m`) | `REQUIRES_OWNER_APPROVAL` |

## 2. Insertion-Depth Derivation
- **Source geometry** ([`isaac_live_scene.py`](../../src/probe1_3d/isaac_live_scene.py)): `hole_depth_m = 0.035 m`, hole mouth `z = 0.035 m`, hole floor `z = 0.000 m`, `peg.length_m = 0.060 m`, `peg.radius_m = 0.010 m`, `hole_radius_m = 0.01045 m` (radial clearance `0.45 mm`).
- **Evidence:** `ep01` achieved max depth `0.1842 mm` (`0.53%` of hole depth) — a rim graze.
- **Derivation:** `0.5 × 0.035 m = 0.0175 m` (`z_tip <= 0.0175 m`) unambiguously proves wall-guided insertion while leaving `17.5 mm` margin above the hole floor (`z = 0.0`). Floor over-penetration (`depth > 0.0351 m`) fails closed.
- **Uncertainty:** Whether partial insertion (`10 mm`) or deeper seating (`25 mm`) is preferred for the pilot is an owner decision.

## 3. Contact-Force Safety Derivation
- **Separation from torque limits:** Franka arm effort limits `(87, 87, 87, 87, 12, 12, 12) N·m` are **joint-space** limits and are not equated to Cartesian force limits (since `F = J^{-T} τ` varies with configuration).
- **Source parameter** ([`franka_peginhole_controller_v2_1.py`](../../src/probe1_3d/franka_peginhole_controller_v2_1.py)): `excessive_force_threshold_n = 25.0 N`.
- **Empirical `ep01` distribution** (79 nonzero contact frames from `phase23z_ep01_trajectory_metrics.csv`):
  - `p50 = 1.97 N`, `p90 = 4.71 N`, `p95 = 9.77 N`, `p99 = 150.00 N`, `max = 496.85 N` (1-step impulse at step 212).
  - Frames `> 25 N`: `3 / 79` (`3.8%`); `> 50 N`: `2 / 79`; `> 100 N`: `1 / 79`.
- **Derivation:** `25.0 N` sustained aligns with the controller's existing limit and sits `2.56×` above `p95` normal contact force. A separate `50.0 N` single-step impulse ceiling is flagged for owner choice because unfiltered PhysX rigid-body contact produces transient 1-step spikes.

## 4. Altitude-Error Derivation
- **Source parameters** ([`franka_peginhole_controller_v2_1.py`](../../src/probe1_3d/franka_peginhole_controller_v2_1.py)): `approach_hover_clearance_m = 0.040 m` (`z = 0.075 m`), `fine_hover_clearance_m = 0.008 m` (`z = 0.043 m`), `min_safe_approach_clearance_m = 0.004 m` (`z = 0.039 m`), `altitude_error_abort_m = 0.050 m`.
- **Live evidence (`phase23ac6-v21-diag-01`):** Elevated home start `z = 0.199354 m` descended smoothly to `z = 0.050765 m` (`15.8 mm` above mouth) with zero aborts, matching offline DH FK (`0.05219 m`) within `1.42 mm`.
- **Derivation:** `0.050 m` matches the controller's existing abort bound and must be gated post initial descent so the elevated `0.199 m` home start does not cause a false abort.

## 5. Final Phase 2.3AC.9 Execution Proposal (NOT EXECUTED)
- **Job ID:** `phase23ac9-v21-full-ep-01` | **Episode ID:** `p16_nominal_approach_v2_01`
- **Horizon:** `400` control steps / `2,000` physics substeps / `80` obs frames / `600s` max wall time (`NVIDIA L40S`)
- **Controller:** `probe1_controller_v2_1` (`a656af07...`, SHA-256 `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75`)
- **Cost estimate:** Warm `~$0.05–$0.07` (deadline max `$0.3901`; possible cold build `~$0.25`; client-side spend guard is not a provider hard cap)
- **STOP:** Awaiting explicit research-owner approval of the three thresholds and one live 400-step run.
