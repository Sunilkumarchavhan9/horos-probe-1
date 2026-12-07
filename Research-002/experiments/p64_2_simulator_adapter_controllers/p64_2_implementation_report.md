# P64.2 Implementation Report — Simulator Adapter & Probe Controller Implementation

**Milestone:** P64.2  
**Program:** HOROS PROBE-1  
**Branch:** `research/probe1-p642-simulator-adapter-controllers`  
**Base Commit:** `a359e6993480c79b007a0b884b213b12c2be5cee` (`origin/main`, PR #79 / P64.1.1)  
**Execution Status:** NON-EXECUTING IMPLEMENTATION & STATIC QUALIFICATION ONLY

## 1. Summary

P64.2 implements the simulator adapter, P0 passive and P1 active probing controllers, shared safety enforcement, and P64.1.1 provenance integration required for the registered active physical probing protocol:

`SAFE PROBE -> DECISION TIMESTAMP -> HELD-OUT CHALLENGE`

No simulator `step()` rollouts, dataset generation, seed allocation, model training, or final holdout evaluation were performed.

## 2. Implemented Software Components

1. **Native Friction-Ramp Adapter (`Research-002/src/world_model_vnext/active_probe_controllers.py`):**
   - `evaluate_friction_at_step` & `FrictionProfileAdapter`
   - Deterministic `constant`, `step`, and `ramp` friction evaluation (`mu(t)`), monotonic step history, `profile_sha256`, `trajectory_sha256`, and explicit `requires_env_extension` reporting (`True` for `ramp`, since `CompliantPreLiftContactEnv._apply_nonstationary_regime()` only natively implements `constant` and regime-A `step` transitions).
2. **Safety Validation Layer (`ProbeSafetyValidator`, `SafetyCheckResult`):**
   - Enforces verified 5D action bounds (`squeeze_mm in [-2.0, 2.0]`, `arm_dz_mm in [-2.0, 5.0]`), `Fn <= 20.0 N`, `Ft <= 15.0 N`, observable slip detection (`max(|state[16:20]|) >= 1.0e-4 m/s`), `probe_contaminated` tracking, and controller stop-on-violation.
3. **Matched P0 & P1 Controllers (`BaseProbeController`, `P0PassiveHoldController`, `P1SafeActiveProbeController`):**
   - Shared contract accepting strictly `0..t_dec` observations (`(T, 23)`), rejecting future leakage (`ts > t_dec`), non-monotonic timestamps, or post-stop calls.
   - `P0PassiveHoldController`: verified 5D zero-hold `[0, 0, 0, 0, 0]` (zero squeeze delta, zero vertical lift delta).
   - `P1SafeActiveProbeController`: deterministic sub-threshold squeeze & micro-shear probing attenuated near soft force margins.
4. **Provenance Integration (`active_probe_simulator.py` & `build_controller_event_record`):**
   - Extended `compute_active_probe_provenance_hash` and `ActiveProbeEventRecord` with backward-compatible optional fields (`controller_arm`, `controller_version`, `controller_config_sha256`) and cross-checks against `FrozenDecisionRecord`.

## 3. Governance Preservation

- `TRAINING_PERMITTED = 0`
- `EXECUTION_AUTHORIZED = 0`
- `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`
- `FINAL_HOLDOUT_EVALUATION = BLOCKED`
- `P64-DIR`, `P64-REG`, `P64-EXEC`, and `D-01`..`D-07` remain `PENDING_HUMAN_SIGN_OFF`.
