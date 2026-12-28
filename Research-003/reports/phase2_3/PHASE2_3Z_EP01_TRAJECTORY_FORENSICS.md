# HOROS PROBE-1 — Phase 2.3Z Trajectory Forensics (`p16_nominal_approach_01`)

**Date:** 2026-12-29
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Mode:** Strictly offline, read-only forensics on a locally verified copy

## 1. Artifact Verification
| Check | Expected | Verified |
|---|---|---|
| Remote path | `/vol/sim_outputs/datasets/p16_nominal_approach_01/p16_nominal_approach_01.json` | downloaded read-only |
| Local copy (untracked) | `Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json` | `1,641,890` bytes |
| Raw file SHA-256 | `8ac24f9f90a71f1be1940003cc40950fc52aa17d258204fe635f07755fd6d424` | **MATCH** |
| Canonical `payload_sha256` | `67f6d9ea7d9ef9a706df7323a8979390b1a0a748ff363d1321a0391e0da4326d` | **MATCH** |
| Schema & counts | `400` frames, `2,000` substeps, `80` obs frames, all finite | **PASS** |

## 2. Outcome Classification
- **Classification:** **`CONTACT_BLOCKED_INSERTION`** (`TASK_SUCCESS = false`)
- Explicit criteria: the peg reached the hole mouth plane (`z ≈ 0.035 m`), achieved `min_radial_err = 0.5007 mm` (outside the `0.4500 mm` radial clearance by **`0.0507 mm`**), made sustained filtered wall contact (`79` non-zero frames, `69` ≥ `0.5 N`), triggered `recovery` `12` times, and stopped at the 400-step horizon without entering the hole.

## 3. Trajectory & Contact Reconstruction (All 400 Frames)
| Metric | Measured Value |
|---|---|
| Stage counts | `approach`: `280`, `contact`: `61`, `alignment`: `46`, `recovery`: `12`, `terminal`: `1` |
| Start `peg_tip` (step `0`) | `[0.33939, 0.00001, 0.19935]` (`rad = 153.66 mm`, `dz = +164.35 mm`) |
| Hole mouth target | `[0.49260, -0.01173, 0.03500]` (`hole_center_discrepancy_m = 0.0`) |
| First contact (step `212`) | `tip = [0.46149, -0.01067, 0.03542]`, peak **`|F| = 496.8504 N`** (`F_z = +496.85 N` → `recovery`) |
| Minimum radial error (step `266`) | **`0.5007 mm`** at `z = 0.03493 m` (`0.0507 mm` outside `0.45 mm` clearance) |
| Maximum insertion depth (step `270`) | **`+0.1842 mm`** (`z = 0.03482 m`) at `rad = 0.598 mm`, rim contact `1.253 N` |
| Final `peg_tip` (step `399`) | `[0.48737, -0.01149, 0.03487]` (`rad = 5.2389 mm`, `dz = -0.13 mm`) |
| Non-zero / ≥ `0.5 N` contact frames | **`79`** / **`69`** (`force_matrix_w` filtered wall sensor) |
| Post-episode `PegHandFixedJoint` drift | `pos_err_m = 7.55e-8 m` (`75.5 nm`), `rot_err_rad = 0.0` |
| Safety flags (`400/400`) | `torque_sat = 0`, `torque_viol = 0`, `vel_viol = 0`, `col_viol = 0` |
| Peak joint velocity / torque | J2 `0.6588 rad/s` (`30.3%` of limit); J2 `3.3106 Nm` (`3.8%` of `87 Nm`) |
| `wrench_6d` availability | `0 / 400` (`null` / `UNAVAILABLE` — not inferred) |

## 4. Physical Failure Mechanism
1. **Free-space altitude droop (`steps 0..211`):** While driving radially from `153.66 mm` to `~31 mm`, `Z` dropped monotonically from `0.199 m` to `0.0354 m` (no altitude hold during `XY_APPROACH`), causing the peg to impact the fixture top surface at step `212` (`496.85 N`).
2. **Near-miss rim blocking (`steps 261..276`):** The peg slid across the fixture top directly toward the hole and peaked at `0.5007 mm` radial error (`0.0507 mm` short of the `0.45 mm` clearance) and `+0.1842 mm` axial depth before rim contact deflected it back out.
3. **Horizon oscillation (`steps 277..399`):** Alternating `approach ↔ alignment ↔ contact ↔ recovery` cycles along the rim (`rad = 2.8–8.7 mm`, secondary spikes `22.88 N` at step `285` and `38.34 N` at step `386`) until step `399`.

## 5. Research Usefulness & Limitations
- **Supports:** Action-conditioned rigid-body motion prediction (`steps 0..211`), real multi-stage contact/sliding/recovery dynamics (`79` non-zero contact frames), and high-fidelity failure analysis (`CONTACT_BLOCKED_INSERTION`).
- **Limitations:** Single trajectory only (does not establish generalization or HCTT training readiness); `wrench_6d` is `UNAVAILABLE`; `496.85 N` spike at step `212` indicates un-damped initial top-face collision that warrants altitude-hold / chamfered approach in a follow-up experiment.

## 6. Generated Outputs
- [`phase23z_ep01_trajectory_metrics.csv`](phase23z_ep01_trajectory_metrics.csv)
- [`phase23z_ep01_analysis_summary.json`](phase23z_ep01_analysis_summary.json)
- [`phase23z_ep01_peg_tip_xyz.svg`](phase23z_ep01_peg_tip_xyz.svg)
- [`phase23z_ep01_errors_and_depth.svg`](phase23z_ep01_errors_and_depth.svg)
- [`phase23z_ep01_contact_and_torques.svg`](phase23z_ep01_contact_and_torques.svg)
