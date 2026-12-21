# HOROS PROBE-1 — EXP-001 Smoke-26 Live Diagnostic Report

**Verdict:** **`FAIL` (Insertion Qualification)** — `FAILED / horizon_reached_no_insertion`  
*(Bounded Diagnostic & Safety: **PASS** — far-field decay eliminated `215 -> 0`, growing limit cycle eliminated `65.07 mm -> 9.93 mm`, `0` contact/collision/limit violations, `400/400` finite telemetry samples verified.)*

---

## 1. Exact Commit & Configuration

| Field | Value |
| --- | --- |
| Job ID | `phase043-modal-smoke-26` |
| Job Kind | `phase043_smoke_collection` |
| FunctionCall ID | `fc-01MAC0YBNKYVFE8W7NSG9AXH8J` |
| Branch | `research/probe1-exp001-smoke04-remediation` |
| Authorized Commit SHA | `e6fe623991d75dbd87630bd0a3560fccd5a14315` (`e6fe623`) |
| Pinned Modal Image | `im-wL9XuJayzChwRHFFcTmd43` |
| GPU / Containers / Retries | `1 × NVIDIA L40S` / `max_containers: 1` / `retries: 0` |
| Episode Horizon | `400` control steps (`100 Hz` control, `20 Hz` obs, `80` HDF5 frames) |
| Frozen GRU Baseline SHA-256 | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged) |
| Controller Settings | Identical to Smoke-25 (`kp=7.5`, `kv=0.35`, `knull=1.5`, `q_ref_braking_decay=0.80`, gated to `radial_err <= 0.035 and vs_n > 0.005 and (dot_cond or mag_cond)`, `lag=±0.03 rad`, `hover_max_lateral_speed=0.03 m/s`, `a_lim=3.5 rad/s²`, `v_lim=0.22 rad/s`) |

---

## 2. Execution & Shutdown Summary

| Metric | Value |
| --- | --- |
| Return Code | `0` |
| Timed Out (execution) | `false` |
| Supervisor Elapsed Runtime | `30.979 s` |
| Last Successful Stage | `manifest_creation_complete` |
| Collection Status | `COMPLETE` (`episodes_collected: 1`, `dataset_valid: true`, `quality_passed: true`) |
| Simulator Shutdown Duration | `15.006 s` |
| Shutdown Timed Out | `true` (bounded 15 s deadline triggered as designed) |
| Shutdown Forced Exit | `false` |
| Shutdown Error | `bounded shutdown (sim.stop/simulation_app.close) timed out after 15.0s` |

---

## 3. Artifact Hashes & Integrity Verification

All artifacts downloaded to `Research-003/experiments/phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/`:

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `collection_manifest.json` | `7,445` | `eeed3f74f117002ef9adc26896ea00e5df50048aa9772f30c8ce9e20434010c8` |
| `collection_manifest.manifest.json` | `264` | `19d9061dd863833131d852bc9949ea064b09c0d0bf7d2e3de082e78eee37d3f1` |
| `collection_supervisor_report.json` | `767` | `3fd662d68c6e639d2300d663984d5c5592955939059e8200bbebf7a03bbc1c25` |
| `collection_progress.json` | `58,499` | `fca2368bb82083c942c63fa445dd41363edd24de067965c8d93897ac8cca566d` |
| `collection_child.stdout.log` | `4,212` | `66fe893e129cdc87a1ca6c6e8b3e27140159996bbd97d2e92c9d1478eba6b4e0` |
| `collection_child.stderr.log` | `15,398` | `157cf97a3354820a10ccaec6262fdd0b816efacb36580153d776a365d815c261` |
| `episodes/ep_pilot_0000.h5` | `78,060` | `769bcdd2e9981d7ef497bf89ca2470298585a2366f765b1559ebf099c38cf203` |
| `episodes/ep_pilot_0000_telemetry.json` | `933,603` | `0d4c0248a541028f3285d4e07947f54a4ea1beca5cc355f09e58240de5f97983` |

### Verification Results
- **Detached manifest SHA-256:** **PASS** (actual matches sidecar `eeed3f74...c8`).
- **Manifest linkage:** **PASS** (`telemetry_path` linked to `ep_pilot_0000_telemetry.json`).
- **HDF5 integrity:** **PASS** (`80` frames at `20 Hz`, `control_hz=100`, all floats finite).
- **100 Hz telemetry completeness:** **PASS** (`400/400` frames, `telemetry_source = measured_live_controller_step`, all values finite).
- **`validate_probe1_dataset.py --require-manifest`:**
  - `manifest_audit`: `sha256_verified: true`, `quality_passed: true`, `provenance_verified: true`.
  - Overall status: `BLOCKED` **solely** due to single-configuration split check: `split_audit: Need at least 3 distinct config_ids for train/val/test split, got 1.` (expected for a 1-episode smoke test).
  - `label_availability`: `contact_labels_available: false`, `risk_labels_available: false`, `quaternions_normalized: false`.

---

## 4. Full Controller Telemetry & Trajectory Analysis (100 Hz, 400 Steps)

### Task Performance
| Metric | Value |
| --- | ---: |
| Initial peg-tip XY error | `161.1610 mm` |
| Peak XY error | `162.0620 mm` (step `1`) |
| Minimum XY error | **`9.5320 mm`** (step `317`) |
| Final XY error | **`9.9300 mm`** (step `399`: `x=+0.10 mm`, `y=-9.93 mm`) |
| X overshoot (`min_x_err_mm`) | `0.4870 mm` (`-0.4870 mm`) |
| Peak `|Y|` error | `44.4530 mm` |
| Max XY velocity | `0.1869 m/s` |
| Fine-alignment threshold | `0.2925 mm` |
| Fine-alignment crossings / steps | `0` / `0` |
| `SAFE_HOVER` entries / duration | `0` / `0` steps |
| `insertion_allowed` steps | `0` |
| Controller states visited | `XY_APPROACH` (`399` steps: `0–398`), `TERMINAL` (`1` step: `399`) |
| Final peg tip / hole mouth | `[0.4999, 0.00993, 0.167933]` / `[0.5, 0.0, 0.035]` |
| Final `insertion_depth_m` | `-0.132933 m` (above hole mouth; max `-0.124569 m`) |

### Braking-Decay Gate Verification
- **Far-field decay activations (`radial_err > 35 mm`):** **`0`** (eliminated Smoke-24's `215` false activations).
- **Near-target decay activations (`radial_err <= 35 mm`):** **`28`** (steps `103–130`, `27.49–34.99 mm`).
- **Decay reason histogram:** `outside_braking_zone: 187`, `not_braking: 93`, `low_speed: 90`, `near_target_braking_dot: 25`, `near_target_braking_mag: 3`, `first_step_init: 1`, `xy_damping_inactive: 1`.

### Key Trajectory Snapshots
| Step | State | Radial Err (mm) | X Err (mm) | Y Err (mm) | `||v_xy||` (m/s) | Decay Reason |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| `0` | `XY_APPROACH` | `161.16` | `+161.16` | `+0.16` | `0.0000` | `first_step_init` |
| `50` | `XY_APPROACH` | `110.41` | `+110.16` | `-7.42` | `0.1254` | `outside_braking_zone` |
| `100` | `XY_APPROACH` | `39.25` | `+38.30` | `+8.55` | `0.1751` | `outside_braking_zone` |
| `150` | `XY_APPROACH` | `44.45` | `+22.38` | `-38.40` | `0.0691` | `outside_braking_zone` |
| `200` | `XY_APPROACH` | `40.15` | `+4.33` | `-39.91` | `0.0462` | `outside_braking_zone` |
| `250` | `XY_APPROACH` | `22.63` | `+3.03` | `-22.43` | `0.0338` | `not_braking` |
| `300` | `XY_APPROACH` | `10.30` | `-0.25` | `-10.29` | `0.0115` | `not_braking` |
| `325` | `XY_APPROACH` | `9.63` | `-0.02` | `-9.63` | `0.0039` | `low_speed` |
| `375` | `XY_APPROACH` | `10.58` | `+0.57` | `-10.56` | `0.0029` | `low_speed` |
| `399` | `TERMINAL` | `9.93` | `+0.10` | `-9.93` | `0.0038` | `xy_damping_inactive` |

### Root-Cause Analysis of Remaining Stall (`y = -9.93 mm`)
1. **Temporary Y deflection during steps `103–130`:** The 28 gated decay activations (`near_target_braking_dot`: 25, `near_target_braking_mag`: 3) occurred as the peg entered `35 mm` while moving obliquely, swinging `y` from `+8.55 mm` (step `100`) to `-38.40 mm` (step `150`).
2. **Slow creep & lag saturation near `10 mm`:** From step `300` onward, `x` settled cleanly to `+0.10 mm`, while `y` crept slowly toward `0` at `0.0027–0.0045 m/s` (below the `0.005 m/s` `low_speed` threshold). At step `399`, `q_ref_lag_max_rad = 0.030000` with J0 at `-0.030 rad` and J6 at `+0.030 rad` (`q_target_minus_q_current` max `0.032561 rad`).

---

## 5. Physical & Simulation Safety Findings

| Check | Result |
| --- | --- |
| Maximum peg-wall contact force | **`0.0 N`** (`0` nonzero frames) |
| Collision count | **`0`** |
| Joint-limit violations | **`0`** |
| Position-limit violations | **`0`** |
| Velocity-limit violations | **`0`** |
| Joint acceleration clipping | **`0` steps** (`clip_reasons: {}`; cleaner than 28-step offline plant) |
| Unsafe descent outside hole | **`0` steps** (`insertion_allowed_steps: 0`) |

---

## 6. Insertion Qualification Outcome

- **Outcome:** **`FAILED / horizon_reached_no_insertion`**
- **Qualified for insertion:** **`NO`** (`fine_aligned_steps = 0`, `SAFE_HOVER` never entered, `insertion_depth_m = -0.132933 m`).
- **Note:** No transient threshold crossings occurred and none are claimed as insertion.

---

## 7. Modal Billing & Execution Accounting

| Metric | Pre-Run (Smoke-24) | Post-Run (Smoke-26) | Smoke-26 Delta |
| --- | ---: | ---: | ---: |
| Metered cost (`2026-12`) | `$3.02372896` | `$3.04372912` | **`+$0.02000016`** |
| Ephemeral apps breakdown | `$3.02128679` | `$3.04354591` | `+$0.02225912` |
| Network egress breakdown | `$0.00353676` | `$0.00353693` | `+$0.00000017` |
| Volumes breakdown | `$0.00019219` | `$0.00019219` | `$0.00000000` |
| Credits applied | `-$3.02000000` | `-$3.04000000` | **`+$0.02000000`** |
| **Actual cash billed** | **`$0.00`** | **`$0.00`** | **`$0.00`** |

*Note: `$5.00` `max_spend_usd` is an estimate guard only, not a hard Modal billing cap. Metered compute cost (`$0.02000016`) is covered by credits; actual cash billed is `$0.00`.*

---

## 8. Comparison with Smoke-20, Smoke-22, Smoke-24 & Smoke-25

| Run | Mode / Steps | Min XY Err | Final XY Err | Peak `|Y|` | Far-Field Decay | Acc Clips | Insertion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Smoke-20 (`2705443`) | Live (`250`) | `1.29 mm` | `4.21 mm` | `34.73 mm` | N/A | N/A | `FAIL` |
| Smoke-22 (`a1964b6`) | Live (`400`) | `0.559 mm` | `65.074 mm` | `64.82 mm` | N/A | N/A | `FAIL` |
| Smoke-24 (`d3221b4`) | Live (`400`) | `31.336 mm` | `31.336 mm` | — | `215` | — | `FAIL` |
| Smoke-25 (`e6fe623`) | Offline plant (`400`) | `0.143 mm` | `0.727 mm` | — | `0` | `28` | Offline only |
| **Smoke-26 (`e6fe623`)** | **Live (`400`)** | **`9.532 mm`** | **`9.930 mm`** | **`44.453 mm`** | **`0`** | **`0`** | **`FAIL`** |

---

## 9. Remaining Limitations & Recommended Next Step

1. **Remaining gap to live insertion:** Live PhysX showed a **9.53 mm minimum / 9.93 mm final** radial error (vs. `0.143 mm` in the simplified offline PD-lag plant), because the `±0.03 rad` lag clamp on J0/J6 and residual Y-axis coupling after the step `103–130` decay burst slowed final convergence below `0.005 m/s`.
2. **Dataset limitations:** Single episode (`1` config ID), no real contact/risk labels yet, no trained GRU checkpoint yet.
3. **Recommended next step (offline, `$0.00`):** Replay Smoke-26's exact 100 Hz telemetry (`ep_pilot_0000_telemetry.json`) to isolate why the `103–130` decay burst amplified the Y swing and why J0/J6 saturated at `±0.03 rad` during slow Y creep (`< 10 mm`). Prepare a targeted, offline-validated fix (e.g., tighter radial gate or per-axis braking check plus steady-state convergence test with realistic joint coupling) **before** requesting owner authorization for any future live run.
