# HOROS PROBE-1 — AC.32 Force Telemetry Analysis

**Date:** 2027-01-01  
**Analyzer Module:** `Research-003/src/probe1_world_model/phase23ac32_force_telemetry_analysis.py`  
**Status:** `READY_FOR_OWNER_REVIEW` *(offline analysis of existing artifacts only)*

## 1. Side-by-Side Measured Comparison (AC.31 Live vs Historical `ep01`)
Generated directly by `analyze_force_telemetry_file()` using `Research-003`'s `.venv-torch` Python interpreter:

| Metric | AC.31 (`p16_nominal_approach_v2_00`) | Historical `ep01` (`p16_nominal_approach_01`) |
|---|---|---|
| Schema version | `probe1_p23p_single_episode_v1.1` | `probe1_p23p_single_episode_v1.0` |
| Sampling mode | `500hz_substep_force_matrix_w` | `100hz_frame_contact_force_n` |
| Control frames | `260` | `400` |
| Valid force samples | `1,300` | `400` |
| Nonzero samples | **`0`** | **`79`** |
| Contact samples (`>= 0.5 N`) | **`0`** | **`69`** |
| Invalid / missing samples | `0` / `0` | `0` / `0` |
| Frame / units mismatches | `0` / `0` | `0` / `0` |
| Non-monotonic timestamps | `0` | `0` |
| State-force inconsistencies | `0` | `0` |
| Force norm min / max (N) | `0.0` / **`0.0`** | `0.0` / **`496.850404`** |
| Force norm mean / median (N) | `0.0` / `0.0` | `1.90571` / `0.0` |
| `fx` min / max / mean (N) | `0.0` / `0.0` / `0.0` | `0.0` / `3.643948` / `0.046597` |
| `fy` min / max / mean (N) | `0.0` / `0.0` / `0.0` | `-32.262482` / `0.035047` / `-0.080578` |
| `fz` min / max / mean (N) | `0.0` / `0.0` / `0.0` | `0.0` / `496.850403` / `1.841506` |
| Force-time integral (N·s) | `0.0` | `7.62284` |
| Contact duration (s) | `0.0` | `0.69` |
| Spikes `>= 25.0 N` | `0` | **`3`** |

## 2. Per-Wall Filter Verification (AC.31 `500 Hz` Artifact)
All four `HoleFixture` wall filters recorded `1,300 / 1,300` finite `AVAILABLE` samples in `world` frame (`units = "N"`):
- `wall_pos_x`: `1,300` samples, `0` nonzero, `min/max/mean/median = 0.0 N`
- `wall_neg_x`: `1,300` samples, `0` nonzero, `min/max/mean/median = 0.0 N`
- `wall_pos_y`: `1,300` samples, `0` nonzero, `min/max/mean/median = 0.0 N`
- `wall_neg_y`: `1,300` samples, `0` nonzero, `min/max/mean/median = 0.0 N`

## 3. Historical `ep01` Top Spikes (`>= 25.0 N`)
| Control Step | Sim Step | Stage | Norm (N) | Vector `[fx, fy, fz]` (N) | `peg_tip_z` (m) | Torque Sat. | Vel. Limit |
|---:|---:|---|---:|---|---:|---|---|
| `212` | `1065` | `recovery` | **`496.850404`** | `[0.009058, 0.035047, 496.850403]` | `0.035419` | `False` | `False` |
| `239` | `1200` | `recovery` | **`52.165146`** | `[0.110487, -32.262482, 40.991737]` | `0.035018` | `False` | `False` |
| `386` | `1935` | `recovery` | **`38.336617`** | `[0.936517, -0.000915, 38.325176]` | `0.034846` | `False` | `False` |

## 4. Scientific Interpretation
- All three `ep01` spikes occur within `[-0.15 mm, +0.42 mm]` of the `z = 0.035 m` rim with zero torque saturation and zero velocity-limit violation.
- The dominant `496.850404 N` spike is almost purely `+Z` (`496.850403 N`), consistent with a vertical rim impact or rigid-body contact impulse.
- Because `ep01` was sampled only at `100 Hz` without `per_filter_norms_n` / `per_filter_vectors_n`, we **cannot** yet distinguish between a single-wall transient impact, multi-wall summed load, or PhysX restitution spike.
- Running AC.32 at `500 Hz` with per-wall filter decomposition will directly resolve this open question.
