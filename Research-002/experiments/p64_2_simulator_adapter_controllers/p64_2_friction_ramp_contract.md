# P64.2 Friction Ramp Contract

## 1. Environment Native Support Audit

Inspection of `CompliantPreLiftContactEnv._apply_nonstationary_regime()` (`Research-002/src/environment/compliant_prelift_env.py`) confirms:
- Native support exists for `constant` friction and regime `"A"` step transitions (`mu_true` stepped at `step_count >= regime_a_transition_step`).
- Regime `"B"` implements a mass ramp, **not** a continuous friction ramp.
- Therefore, `CompliantPreLiftContactEnv` does **not** natively implement continuous friction ramps (`env_native_supported = False` for `ramp`).

## 2. Adapter Mathematical Specification

`evaluate_friction_at_step(profile: FrictionProfileSpec, step_timestamp: int) -> float` implements:

- `constant`: `mu(t) = initial_mu`
- `step`: `mu(t) = initial_mu` if `t < transition_step` else `target_mu`
- `ramp`:
  ```text
  alpha = clip((t - ramp_start_step) / (ramp_end_step - ramp_start_step), 0.0, 1.0)
  mu(t) = initial_mu + alpha * (target_mu - initial_mu)
  ```

## 3. Provenance & Validation Rules

- `step_timestamp` must be a non-bool integer `>= 0`.
- When `record=True`, `FrictionProfileAdapter.evaluate_mu()` enforces strictly increasing timestamps (`t > prev_t`) and appends `(t, mu)` to `effective_mu_by_step`.
- `profile_sha256` and `trajectory_sha256` provide deterministic SHA-256 digests over the profile specification and recorded trajectory.
- `requires_env_extension` is `True` for `ramp` profiles and `False` for `constant` and `step` profiles.
