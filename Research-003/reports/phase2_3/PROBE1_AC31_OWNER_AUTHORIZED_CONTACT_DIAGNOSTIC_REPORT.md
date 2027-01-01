# HOROS PROBE-1 — AC.31 Owner-Authorized Contact Diagnostic Report

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `f82eaa30ef743403d0d0f1b3af247e3bc4ec4fc0` *(AC.29–AC.30 local uncommitted, preserved)*  
**Execution Decision:** **`STOPPED BEFORE LAUNCH — FAIL-CLOSED PRECONDITIONS NOT MET`**  
**Live Modal / GPU / Isaac Sim Executed:** **NO** (`0` launches, `0` retries, `$0.00` spent, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`)

## 1. Executive Summary
The owner approved the AC.31 single-run diagnostic *scope*, but **four fail-closed stop conditions** prevented launching the simulator without violating AC.31 Sections 3, 5, and 12:
1. **Unresolved numerical safety envelope:** All **7** qualification safety thresholds in `phase23ac8_qualification_spec.py` remain `None / REQUIRES_OWNER_APPROVAL` — including `max_allowed_force_impulse_ns`, which has **no numeric proposal at all**. Per AC.31 Section 3: *"approval does not create numerical values... If any required threshold cannot be established from authoritative evidence, stop before launching."*
2. **Unwired diagnostic artifact return across Modal:** `modal_sim_app.py` does **not** yet invoke `phase23ac29_diagnostic_artifact.py` or return raw `telemetry_frames` outside the `20,000`-byte stdout cap. Launching now would repeat AC.27's truncation and lose raw `500 Hz` `force_matrix_w` frames.
3. **Unfrozen step count & config hash:** No exact `max_control_steps` was approved in AC.31 (AC.30 proposed `260`–`300`). Below is the proposed canonical `260`-step config hash awaiting owner confirmation.
4. **Expired AC.27 single-run authorization:** `fc-01MB7Z4CWCFH0GAAX63GBJ406K` consumed the prior single-run authorization.

## 2. Proposed Frozen Contact Diagnostic Configuration (NOT YET LAUNCHED)
- **Canonical SHA-256:** `c269b95a522ae0b5eb73f407f4e33277ffe1c4b79a4f7113ab4ba39ac2d02442`
- **ID:** `phase23ac31-v21-contact-01` | **Episode:** `p16_nominal_approach_v2_00` | **Controller:** `probe1_controller_v2_1`
- **Image:** `im-wL9XuJayzChwRHFFcTmd43` | **GPU:** `1 × L40S` | **Isaac Sim:** `5.1.0`
- **Steps:** `260` control steps (`100 Hz`) / `1,300` physics substeps (`500 Hz`, `5`/step)
  - *Rationale:* AC.27 reached `z = 0.050765 m` (`15.765 mm` above `z = 0.035 m` rim) at step `200`; at `z_step_limit_m = 0.0010 m`/step, `16` vertical steps reach the rim, plus `44` settling/contact-observation steps = `260` total (smallest defensible budget inside AC.30's `260–300` range).
- **Timeouts & guard:** `max_duration_seconds = 900`, `startup_timeout = 300`, `shutdown_timeout = 15`, `retries = 0`, `max_spend_usd = 1.00` (client-side estimate guard only).
- **Boundaries:** `training_permitted = 0`, `persistence_enabled = 0`, `allow_diagnostic_artifact_return = true` (non-dataset path).

## 3. Seven Unresolved Safety Thresholds (`phase23ac8_qualification_spec.py`)
| Threshold | Value | Proposal | Status |
|---|---|---|---|
| `min_required_insertion_depth_m` | `None` | `0.0175 m` | `REQUIRES_OWNER_APPROVAL` |
| `approved_min_stable_insertion_frames` | `None` | `5 frames` | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_contact_force_n` | `None` | `25.0 N` (controller heuristic) | `REQUIRES_OWNER_APPROVAL` |
| `approved_sustained_force_min_duration_s` | `None` | `0.02 s` | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_peak_contact_force_n` | `None` | `50.0 N` (2× heuristic) | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_force_impulse_ns` | `None` | **None** | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_altitude_error_m` | `None` | `0.050 m` (controller abort) | `REQUIRES_OWNER_APPROVAL` |

## 4. Exact Validation Outcomes (Not Run)
- `PAYLOAD_GENERATED`: **NOT RUN**
- `ARTIFACT_RETURNED`: **NOT RUN**
- `ARTIFACT_INTEGRITY_VERIFIED`: **NOT RUN**
- `CONTACT_DETECTED`: **NOT RUN**
- `FORCE_TELEMETRY_VALID`: **NOT RUN**
- `CONTACT_DIAGNOSTIC_ACCEPTED`: **NOT RUN**
- Historical `ep01` `496.85 N` anomaly: **Unresolved** (requires live `500 Hz` `force_matrix_w` with full raw frame retrieval).

## 5. Exact Actions Needed Before AC.31 Can Launch
1. Wire `phase23ac29_diagnostic_artifact.py` into `modal_sim_app.py` (with explicit non-dataset artifact return, e.g. returning the compressed/base64 payload or writing to `/vol/sim_outputs/diagnostics/` only when `allow_diagnostic_artifact_return=True` and `PERSISTENCE_ENABLED=0`).
2. Confirm explicit approval of config SHA-256 `c269b95a522ae0b5eb73f407f4e33277ffe1c4b79a4f7113ab4ba39ac2d02442` (`260` control steps) — **or** specify your chosen step cap and abort force bounds.
3. Explicitly waive (diagnostic-only) or supply numerical values for the 7 qualification thresholds (including `max_allowed_force_impulse_ns`).
4. Confirm you still want Path A (`im-wL9XuJayzChwRHFFcTmd43`) and authorize this single new launch.
