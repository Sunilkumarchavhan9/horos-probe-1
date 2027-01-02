# HOROS PROBE-1 — AC.34 First Contact Qualification Runbook

**Date:** 2027-01-02  
**Executable Status:** **NON-EXECUTABLE** *(all 14 parameters remain `null`; `AC33R-D4` unresolved)*

## Fixed Target Specification
- **Controller:** `probe1_contact_touch_diagnostic_ac32s_v1.0` (`franka_contact_touch_diagnostic_ac32s.py`, SHA-256 `118BAA048377605A014EE4261D6786A2691AF7F579DB9A67A6AFFB411AA64029`)
- **Review Config:** `phase23ac33_contact_touch_review_01.json` (SHA-256 `25096A4ECA085D298A1E0FA8F354EDF1EFA9810FE7060A5363D20BD8F9CCAE75`)
- **Simulator / GPU:** Isaac Sim 5.1.0, `im-wL9XuJayzChwRHFFcTmd43`, `1 × NVIDIA L40S`
- **Timing:** Physics `500 Hz` (`0.002 s`), decimation `5`, control `100 Hz` (`0.010 s`), obs `20 Hz`
- **Mandatory Substep Telemetry:** `5` `500 Hz` `force_matrix_w` norms per control step (`4` wall filters); zero 100 Hz fallback (`AC33R-D2`)
- **Orientation Gate:** Downward unit-quaternion validated inside controller `step()` + harness defense-in-depth (`AC33R-D3`)
- **Limits:** Execution timeout `900 s`, startup timeout `300 s`, shutdown timeout `15.0 s`, retries `0`
- **Cost Methodology:** `$2.30/hr` L40S rate (55 s AC.31 run est. `~$0.0351`); client-side estimate guard `$1.00` *(not a hard server-side billing cap)*
- **Artifact Transport:** `modal_rpc_zlib_b64_v1` via ephemeral `/tmp` JSON (`validate_ephemeral_payload_path`, unlinked in `finally`); verify both compressed & canonical `payload_sha256`
- **Controls:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`

## Preconditions Before Generating Any Executable Config
1. `AC33R-D4` closed via passing lifecycle-only qualification (`PROBE1_AC34_LIFECYCLE_QUALIFICATION_PROTOCOL.md`).
2. Owner supplies and approves explicit values for all 14 parameters (`PROBE1_AC34_ENGINEERING_PARAMETER_DECISION_REGISTER.md`).
3. Fresh frozen configuration created and hashed; owner issues hash-bound authorization manifest.

## Abort Conditions
- Missing/corrupt/non-finite `500 Hz` substep force telemetry (`AC33R-D2`)
- Invalid or non-downward peg quaternion (`AC33R-D3`)
- Substep force peak ≥ owner-approved `abort_force_threshold_n`
- Timestep jump ratio > owner-approved `max_dt_jump_ratio`
- Descent depth > owner-approved `max_below_rim_m` or duration > `max_descent_duration_s`
- Timeout, unexpected exception, or `SHUTDOWN_INCOMPLETE`
