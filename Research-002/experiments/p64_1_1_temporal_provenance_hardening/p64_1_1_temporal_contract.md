# P64.1.1 — Temporal Decision-Boundary Contract

**Environment Convention (`CompliantPreLiftContactEnv`):**
- `reset()` initializes integer `step_count = 0` (`sim_time_s = 0.0 s`).
- Each `step(action)` increments `step_count += 1` (`dt = 0.01 s`).
- Per `horos_pre_failure_prediction_experiment_design.md`, at decision time `t_dec`, the model may read observations and actions at indices `0 .. t_dec` inclusive.

**Enforced Invariants (`SafeProbeSession` & `FrozenDecisionRecord`):**
1. Every recorded probe step carries an explicit integer `step_timestamp >= probe_start_timestamp` that is strictly increasing (`step_timestamp > prev_ts`; no duplicates, no out-of-order steps).
2. `observation_timestamps` and `action_timestamps` are stored on `FrozenDecisionRecord` and included in `record_sha256`.
3. `max(observation_timestamps) <= decision_timestamp` and `max(action_timestamps) <= decision_timestamp`, and `observation_timestamps[-1] == action_timestamps[-1] == decision_timestamp` (rejecting both future probe observations `t > t_dec` and decisions beyond available history).
4. `probe_start_timestamp <= decision_timestamp < challenge_start_timestamp`.
5. `decision_timestamp < first_observable_slip_timestamp` (`max(abs(next_states[t, 16:20])) >= 1e-4 m/s`).
