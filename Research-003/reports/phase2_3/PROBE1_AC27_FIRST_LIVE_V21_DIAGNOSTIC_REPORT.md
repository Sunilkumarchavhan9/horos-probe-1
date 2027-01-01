# HOROS PROBE-1 — AC.27 First Live V2.1 Diagnostic Report

**Date:** 2027-01-01  
**Job ID:** `phase23ac13-v21-telemetry-01`  
**Modal Function Call ID:** `fc-01MB7Z4CWCFH0GAAX63GBJ406K`  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Wall-Clock Runtime:** `53 s` (est. cost **`~$0.0339 USD`** at `$2.30/hr`; well below `$1.00` client-side estimate guard)  
**Retries:** `0` | **Persisted:** `false` | **Training:** `false`

## 1. Outcome Distinction
| Outcome | Result | Evidence |
|---|---|---|
| **Simulator launched successfully** | **YES** | Reused existing pinned image `im-wL9XuJayzChwRHFFcTmd43` on `NVIDIA L40S` (`45508 MiB`, Driver `620.70.10`, CUDA `true`, Vulkan ICD `true`) |
| **Telemetry captured successfully** | **YES** | `200` control steps (`100 Hz`), `1,000` physics substeps (`500 Hz`), `40` obs frames (`20 Hz`), `schema_version = probe1_p23p_single_episode_v1.1`, `timestamps_valid = true`, `scene_integrity_pre = true`, `scene_integrity_post = true` |
| **Telemetry passed dataset qualification** | **NO** *(expected)* | `diagnostic_only = true` (200 vs 400 steps), all 7 owner safety thresholds remain `REQUIRES_OWNER_APPROVAL`, and `shutdown_mode = "SHUTDOWN_INCOMPLETE"` (`15.007 s` shutdown timeout) |

## 2. Owner Authorization Evidence
- **NVIDIA Isaac Sim 5.1.0 EULA:** `approver = sunil@horoslab.org`, `accepted_at = 2027-01-01T06:26:22Z`.
- **Modal image (Path A):** `im-wL9XuJayzChwRHFFcTmd43` (worked on first attempt; zero rebuild).
- **NGC secret:** `HOROS_USE_NGC_RUNTIME_SECRET` unset (`secrets: []`).
- **Execution boundaries:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `--approve-remote-artifact-write` omitted, single invocation only.
- **Local client fix:** Installed pinned `numpy==1.26.4` into isolated `%USERPROFILE%\.venvs\horos-modal` to satisfy local `sim_assets.py` import (`.venv-torch/` untouched).

## 3. Live Telemetry Measurements
- **Provenance:** `probe1_controller_v2_1`, SHA-256 `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75` (`PASS`)
- **Arm B manifest:** `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1` (`PASS`)
- **Episode payload SHA-256:** `0ee5474286ebd54ea42d45d49b434c20a1d95377c09149335756b6c2f0f05c3f`
- **Peg-tip altitude (`z`):** `0.199354 m` (initial) → **`0.050765 m`** (final/min — stopped `15.8 mm` above the `0.035 m` hole mouth rim)
- **Radial alignment error:** `0.153657 m` (initial) → **`0.009841 m`** (final), **`min = 0.000865 m`**
- **Minimum joint-limit margin:** `0.25696 rad` (`panda_joint4`, `step=12`) — zero joint-limit violations
- **500 Hz contact-force telemetry:** `1,000 / 1,000` substep samples evaluated; `peak = 0.0 N`, `accumulated_force_magnitude_integral = 0.0 N*s` (no contact occurred because the 200-step approach ended at `z = 0.050765 m`, above the `z = 0.035 m` rim)
- **Historical `ep01` `496.85 N` anomaly note:** `ep01` hit the rim at `step=212` (`z = 0.03542 m`). Because this diagnostic stopped at `step=200` (`z = 0.050765 m`), a separate authorized **400-step** V2.1 diagnostic is needed to observe hole-rim contact at `500 Hz`.

## 4. Qualification Gates Summary
- `controller_provenance`: `PASS`
- `training_disabled`: `PASS`
- `scene_integrity_pre_and_post`: `PASS`
- `no_abort_snapshot`: `PASS`
- `episode_steps_complete`: `FAIL` (200 vs 400-step dataset requirement)
- `not_diagnostic_only_dataset`: `FAIL` (diagnostic-only isolation working as designed)
- `shutdown_honestly_classified`: `FAIL` (`unrecognized shutdown_mode='SHUTDOWN_INCOMPLETE'`)
- All 5 threshold gates (`insertion_depth_gate`, `contact_force_peak_gate`, `contact_force_sustained_gate`, `contact_force_impulse_gate`, `altitude_error_gate`): `REQUIRES_OWNER_APPROVAL`

## 5. Failures & Warnings
- **Simulator shutdown timeout:** `shutdown_timed_out: true` after `15.007 s` (`shutdown_mode: "SHUTDOWN_INCOMPLETE"`, `returncode: 1`, `status: "DIAGNOSTIC_COMPLETED_SHUTDOWN_UNVERIFIED"`). Zero impact on the 200 collected control steps or 1,000 physics substeps.
- **Observed runtime attestation note:** `isaacsim_version` / `isaaclab_version` reported `"UNVERIFIED"` in the worker's runtime attestation dict (GPU/driver/CUDA/Vulkan verified).
- **Non-fatal Isaac Sim warnings:** ECC enabled, `validateIommu` warning, `enable_external_forces_every_iteration=False`, RigidBodyView non-root link warnings.

## 6. Recommended Next Sequence (Do NOT Start Automatically)
1. Recognize `"SHUTDOWN_INCOMPLETE"` cleanly in `phase23ac8_qualification_spec.py` (or pass `--allow-forced-exit` after clean collection on future runs).
2. Obtain owner authorization for **one 400-step V2.1 diagnostic** to actually cross `z = 0.035 m` and capture `500 Hz` `force_matrix_w` contact/rim-impact data (resolving the historical `ep01` `496.85 N` spike).
3. Calibrate `coupled_effective` on live V2.1 data, approve the 7 safety thresholds, collect a disjoint multi-seed V2.1 dataset, and only then train `FrankaHCTTWorldModel`.
