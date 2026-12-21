# HOROS PROBE-1 — EXP-001 Smoke-26 Live Preflight Report

**Decision:** `GO_FOR_OWNER_AUTHORIZATION`  
**Execution Status:** **NOT EXECUTED** (`DRY_RUN_ONLY`, `$0.00` spent; awaiting explicit owner authorization)  
**Experiment ID:** `phase043-modal-smoke-26`  
**Job Kind:** `phase043_smoke_collection`

---

## 1. Repository & Baseline Verification

| Field | Value |
| --- | --- |
| Repository | `Sunilkumarchavhan9/horos-probe-1` |
| Branch | `research/probe1-exp001-smoke04-remediation` |
| Committed SHA (code under test) | `e6fe623991d75dbd87630bd0a3560fccd5a14315` (`e6fe623`) |
| Push Status | Pushed to `origin/research/probe1-exp001-smoke04-remediation` |
| Frozen GRU Baseline SHA-256 | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged) |
| `git diff --check` | Clean (exit code `0`) |
| Pre-existing Unrelated Edits | Preserved untouched (`M Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE16B_CONTROL_BANDWIDTH_REPORT.md` leading space on line 1; untracked `Research-002/experiments/...`, `Research-003/experiments/...`) |

### Committed Smoke-25 Change Set (`e6fe623`)
4 files changed, 236 insertions(+), 8 deletions(-):
- `Research-003/src/probe1_3d/franka_peginhole_controller.py` (gated `q_ref_braking_decay` activation only, lines 823–840)
- `Research-003/tests/test_smoke24_preflight.py`
- `Research-003/tests/test_smoke25_gated_qref_decay.py`
- `Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE25_OFFLINE_REMEDIATION_REPORT.md`

---

## 2. Preserved Smoke-25 Controller Settings & Safety Invariants

All controller gains, geometry constants, and safety limits are preserved identically to Smoke-25 (`e6fe623`):

| Parameter | Value | Status |
| --- | --- | --- |
| `kp_xy_vel_s1` | `7.5` | Preserved |
| `kv_xy_damp` | `0.35` | Preserved |
| `nullspace_posture_gain_s1` | `1.5` | Preserved |
| `q_ref_braking_decay` | `0.80` | Preserved |
| Decay activation predicate | `radial_err <= 0.035 and vs_n > 0.005 and (dot_cond or mag_cond)` | Smoke-25 remediation |
| `q_ref` lag clamp | `±0.03 rad` | Preserved |
| `hover_max_lateral_speed_m_s` | `0.03 m/s` | Preserved |
| Joint acceleration limit | `3.5 rad/s²` (`a_lim = 3.5`) | Preserved |
| Joint velocity limit | `0.22 rad/s` (`v_lim = 0.22`) | Preserved |
| Coarse alignment threshold | `0.004 m` (`4.00 mm`) | Preserved |
| Fine alignment threshold | `0.0002925 m` (`0.2925 mm`) | Preserved |
| Safe-hover clearance | `0.008 m` (`8.00 mm`) | Preserved |
| Hole radius / Peg radius | `0.01045 m` / `0.01000 m` | Preserved |
| Frozen GRU baseline SHA-256 | `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` | Preserved |

### Decay Reason Telemetry Semantics
- `near_target_braking_dot`
- `near_target_braking_mag`
- `outside_braking_zone`
- `not_braking`
- `low_speed`
- `xy_damping_inactive`

---

## 3. Offline Test & Validation Results

| Suite | Result |
| --- | --- |
| Focused (`test_smoke23_qref_phase_lag.py`, `test_smoke24_preflight.py`, `test_smoke25_gated_qref_decay.py`) | **`10 passed in 3.52s`** |
| Full `Research-003/tests` | **`361 passed, 3 skipped in 21.51s`** |
| `git diff --check` | Clean (exit code `0`) |

### Smoke-25 Offline Plant Summary (vs. Prior Smokes)

| Run | Mode | Min XY Error | Final XY Error | Far-Field Decay Activations |
| --- | --- | --- | --- | --- |
| Smoke-20 (`2705443`) | Live (`250` steps) | `1.29 mm` (f=48) | `4.21 mm` | N/A |
| Smoke-22 (`a1964b6`) | Live (`400` steps) | `0.559 mm` (s=336) | `65.074 mm` | N/A |
| Smoke-24 (`d3221b4`) | Live (`400` steps) | `31.336 mm` | `31.336 mm` | `215/400` (`braking_dot`) |
| Smoke-25 (`e6fe623`) | Offline 7-DoF PD-lag plant (`400` steps) | **`0.143 mm`** (`< 0.2925 mm`) | **`0.727 mm`** | **`0`** |
| Smoke-25 replay of Smoke-24 | Offline replay | — | — | **`0`** |

---

## 4. Acceleration-Clipping Analysis (All 28 Steps in Smoke-25 Plant)

In the 400-step Smoke-25 offline 7-DoF PD-lag plant (`q[0] += 0.09`):
- **Total acceleration-clipped steps:** `28`
- **Breakdown by controller state:** `SAFE_HOVER: 17`, `XY_APPROACH: 10`, `TERMINAL: 1`
- **Clip reason:** `['joint_acceleration_limit']` only on all 28 steps (`0` velocity-limit clips, `0` position-limit clips).
- **Interpretation:** All 28 clips occur cleanly at `SAFE_HOVER` `4.00 mm` transition boundaries under direction-preserving `FRANKA_MAX_JOINT_ACC_RAD_S2` limiting (plus single steps at `178` and `399`).

| Step Range | Count | State | Radial Error (mm) | Decay Reason |
| --- | --- | --- | --- | --- |
| `178` | `1` | `XY_APPROACH` | `6.23` | `near_target_braking_mag` |
| `271–272` | `2` | `SAFE_HOVER` | `3.71`, `3.98` | `near_target_braking_dot` |
| `273` | `1` | `XY_APPROACH` | `4.24` | `near_target_braking_dot` |
| `324–330` | `7` | `SAFE_HOVER` | `3.97 -> 2.04` | `near_target_braking_mag` |
| `363–365` | `3` | `XY_APPROACH` | `4.04 -> 4.16` | `near_target_braking_dot` |
| `366–370` | `5` | `XY_APPROACH` | `4.20 -> 4.33` | `low_speed` |
| `381–388` | `8` | `SAFE_HOVER` | `3.96 -> 3.08` | `not_braking` |
| `399` | `1` | `TERMINAL` | `0.92` | `xy_damping_inactive` |

**Smoke-26 live check requirement:** Post-run analysis must inspect all live acceleration-clipped steps in `ep_pilot_0000_telemetry.json`, verify `clip_reasons`, confirm zero velocity/position limit violations, and compare clip count and state placement against the 28-step offline baseline.

---

## 5. Smoke-26 Live Configuration & Dry-Run Verification

Dry-run executed **without** `--execute` (exit code `0`):

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-26 `
  --job-kind phase043_smoke_collection `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --episode-steps 400 `
  --max-duration-seconds 900 `
  --max-spend-usd 5.0
```

| Field | Dry-Run Output |
| --- | --- |
| `status` | `DRY_RUN_ONLY` |
| `dry_run` | `true` |
| `gpu_provisioned` | `false` |
| `remote_image_built` | `false` |
| `isaac_sim_executed` | `false` |
| `credits_spent` | `0.0` |
| `episode_steps` | `400` |
| `output_dir` | `/vol/sim_outputs/datasets/phase043-modal-smoke-26` |
| `pinned_image_id` | `im-wL9XuJayzChwRHFFcTmd43` (`local_dir_layer_sync_expected: true`, `uses_from_dockerfile: false`) |
| `gpu_type` / `gpu_count` | `L40S` / `1` |
| `max_containers` / `min_containers` / `buffer_containers` | `1` / `0` / `0` |
| `max_inputs` / `retries` / `single_use_containers` | `1` / `0` / `true` |
| `total_lifecycle_deadline_seconds` | `900` |
| `reserved_startup_and_teardown_seconds` | `180` |
| `physics_subprocess_timeout_seconds` | `180` |
| `modal_function_timeout_seconds` | `900` |
| Bounded shutdown deadline | `15 s` (`self._sim.stop()` + `simulation_app.close()`) |

### Cost Estimate & Billing Caveat
- **Estimated warm-image maximum (900 s deadline):** `$0.5852`
- **Typical single 400-step run (~31–36 s):** `~$0.02–$0.05`
- **Configured `max_spend_usd`:** `$5.00` — **Warning:** `is_hard_billing_cap: false`. This parameter is an estimate guard only, not a hard Modal billing cap.

---

## 6. Required Post-Run Telemetry, Artifact Integrity & Insertion Qualification Checks

After an authorized live Smoke-26 run completes, verify all of the following before drawing conclusions:

1. **Artifact completeness & detached integrity:**
   - `ep_pilot_0000.h5` exists, is readable, and contains finite values.
   - `ep_pilot_0000_telemetry.json` sidecar exists with complete 100 Hz (400-step) records linked in the manifest.
   - `collection_manifest.json` and detached SHA-256 sidecar verify cleanly.
   - `validate_probe1_dataset.py --require-manifest` passes.
2. **Gated braking-decay behavior (live Isaac Sim):**
   - `0` far-field decay activations when `radial_err > 0.035 m`.
   - Confirm whether `near_target_braking_dot` / `near_target_braking_mag` activate cleanly inside `35 mm`.
   - Verify minimum and final peg-tip XY error, oscillation peaks, `q_target - q_current`, and `v_cmd` vs. measured velocity.
3. **Acceleration clipping:**
   - Enumerate every clipped step, state, radial error, decay reason, and clip reason.
   - Confirm no uncommanded velocity-limit or joint-position-limit violations.
4. **Insertion qualification (all required):**
   - Valid peg-tip geometry and `fine_aligned` (`radial_err <= 0.2925 mm`).
   - Valid, finite contact-sensor measurement.
   - Actual peg-tip at or below safe-hover plane (`8.00 mm` clearance) with lateral speed gate satisfied (`< 0.03 m/s`).
   - Verified physical insertion depth and contact-force trace with no outer-fixture collision.
5. **Runtime, billing & shutdown:**
   - Report actual runtime, metered/billed cost, and bounded shutdown status separately.

---

## 7. Proposed Live Execution Command (Requires Owner Authorization — DO NOT RUN YET)

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-26 `
  --job-kind phase043_smoke_collection `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --episode-steps 400 `
  --max-duration-seconds 900 `
  --max-spend-usd 5.0 `
  --execute `
  --accept-nvidia-eula `
  --eula-accepted-at "2026-12-17T18:51:02Z" `
  --eula-source founder_explicit_authorization `
  --approve-existing-image-use `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "Sunil Kumar Chavhan"
```

---

## 8. Authorization Stop

- Smoke-26 has **not** been executed.
- Training has **not** been started.
- Pilot-03 has **not** been launched.
- Awaiting explicit owner authorization to execute the single bounded `phase043-modal-smoke-26` diagnostic on commit `e6fe623991d75dbd87630bd0a3560fccd5a14315`.
