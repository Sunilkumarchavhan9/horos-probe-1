# P64.2 Controller Architecture

## 1. Verified 5D Action Semantics

From `CompliantPreLiftContactEnv.step()` (`Research-002/src/environment/compliant_prelift_env.py`, lines 382–399):
- `action[0:4]`: per-finger radial squeeze deltas in mm, clipped to `[-2.0, 2.0]`. Zero (`0.0`) holds current finger radial indentation.
- `action[4]`: vertical arm displacement `arm_dz_mm` in mm, clipped to `[-2.0, 5.0]`. Zero (`0.0`) commands zero vertical lift.

## 2. Shared Controller Contract (`BaseProbeController`)

Both `P0PassiveHoldController` and `P1SafeActiveProbeController` inherit from `BaseProbeController` and share:
- Identical observation input interface: `observation_history` of shape `(T, 23)` and strictly increasing `observation_timestamps` in `[0, t_dec]`.
- Strict causal isolation: any timestamp `> decision_timestamp` raises `ContractViolationError`.
- Shared `ProbeSafetyValidator` enforcement prior to action emission.
- Auditable `action_history` of `ControllerActionRecord` entries and deterministic `config_sha256`.

## 3. P0 vs P1 Design

| Property | P0 (`P0PassiveHoldController`) | P1 (`P1SafeActiveProbeController`) |
|---|---|---|
| `arm_id` | `"P0"` | `"P1"` |
| `controller_version` | `"p0_passive_hold_v1.0"` | `"p1_safe_active_probe_v1.0"` |
| Action policy | `np.zeros(5)` (hold radial squeeze & 0 vertical lift) | Sinusoidal sub-threshold squeeze (`amplitude=0.25 mm`) + half-period vertical micro-perturbation (`0.10 mm`) |
| Soft force attenuation | N/A (zero action) | Attenuates positive squeeze above `soft_normal_margin_n=17.5 N`; zeros micro-lift above `soft_shear_margin_n=12.5 N` |
| Observation window | `0..t_dec` only | `0..t_dec` only |
