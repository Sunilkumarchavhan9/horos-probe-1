# P64.2.1 Unified Observation Contract

## 1. Environment `_get_obs()` Mapping

From `CompliantPreLiftContactEnv._get_obs()` (`Research-002/src/environment/compliant_prelift_env.py`, lines 548–558), `observation_from_env_dict()` maps:
- `finger_pos` `(4, 3)` -> `state[0:12]`
- `finger_fn` `(4,)` -> `state[12:16]`
- `delta_dot_t` `(4,)` -> `state[16:20]`
- `obj_pos` `(3,)` -> `state[20:23]`
- `finger_ft` `(4, 2)` -> `ControllerObservation.finger_ft` (kept separate and mandatory)
- Optional metadata (`obj_vel`, `a_z`, `dt_ms`, `gamma`, `source`) -> `ControllerObservation.metadata`

## 2. Fail-Closed Validation Rules

- Missing or `None` `finger_pos`, `finger_fn`, `finger_ft`, `delta_dot_t`, or `obj_pos` raises `ContractViolationError` (never zero-filled or inferred).
- Shape mismatches or non-finite (`NaN`/`Inf`) entries raise `ContractViolationError`.
- `timestamp` must be a non-bool integer `>= 0`; observation sequences must be strictly increasing and `<= decision_timestamp`.
