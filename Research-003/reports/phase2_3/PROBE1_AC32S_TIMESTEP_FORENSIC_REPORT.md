# HOROS PROBE-1 — AC.32S Timestep Forensic Report

**Date:** 2027-01-01  
**Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`**  
**Evidence Sources:** Live AC.31 (`ac31_contact_diagnostic_payload.json`) and historical `ep01` (`p16_nominal_approach_01.json`), both unmodified.

## 1. Authoritative Timing Architecture (Verified from Live Payloads)

| Quantity | Verified Value | Frequency | Source Field |
|---|---:|---:|---|
| Physics timestep (`physics_dt_s`) | `0.002 s` | **`500 Hz`** | `physics_dt_s` / `substep_contact_forces[0].dt_s` |
| Decimation (`substeps_per_control`) | `5` | — | `decimation` |
| Controller update timestep (`dt_s`) | `0.01 s` | **`100 Hz`** | `control_hz` / `telemetry_frames[0].dt_s` |
| Controller action application | `1` target per `5` physics substeps | **`100 Hz`** | Held across 5 physics substeps |
| Robot-state telemetry frame rate | `0.01 s` | **`100 Hz`** | `telemetry_frames` (`timestamp_ns` step = `10,000,000 ns`) |
| Contact sensor substep sampling (`v1.1`) | `0.002 s` | **`500 Hz`** | `substep_contact_forces` (AC.31) |
| Legacy `ep01` contact sampling (`v1.0`) | `0.01 s` | **`100 Hz`** | `contact_force_n` only (no substep array) |
| Observation camera frame rate | `0.05 s` | **`20 Hz`** | `obs_hz` |

## 2. Fail-Closed Timestep Validation in AC.32S
`FrankaContactTouchDiagnosticAC32S.step()` enforces:
1. Missing (`None`), `bool`, non-numeric, `<= 0`, or non-finite `control_dt_s` → immediate `ABORT`.
2. Optional `expected_control_dt_s` mismatch (`> 1e-4 s`) → immediate `ABORT` (`control_dt_mismatch`).
3. Abrupt timestep jump (`dt_s > prev_dt_s * max_dt_jump_ratio`) → immediate `ABORT` (`abrupt_timestep_jump`).
4. Invalid, negative, or non-monotonic `timestamp_ns` → immediate `ABORT`.
