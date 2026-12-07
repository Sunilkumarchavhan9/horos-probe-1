# P64.2.1 Action & Observation Trace Integrity

## 1. Event-Construction Verification (`verify_controller_decision_trace`)

Before `build_controller_event_record()` constructs an `ActiveProbeEventRecord`, it verifies:
1. `FrozenDecisionRecord.verify_integrity()` passes.
2. `decision_record.arm_id == controller.arm_id`.
3. `decision_record.config_hash == controller.config_sha256`.
4. `tuple(rec.step_timestamp for rec in controller.action_history) == decision_record.action_timestamps`.
5. `decision_record.action_history.shape == (len(controller.action_history), 5)`.
6. `np.allclose(ctrl_actions, decision_record.action_history, atol=1e-6, rtol=0.0)`.
7. No post-decision actions (`max(ctrl_ts) <= decision_record.decision_timestamp`).
8. No future observations (`max(decision_record.observation_timestamps) <= decision_record.decision_timestamp`).

## 2. Reproducibility & P64.1.1 Preservation

- `compute_action_trace_sha256(controller.action_history)` provides a canonical SHA-256 digest over the controller action trace.
- All P64.1.1 `ActiveProbeEventRecord` and `ActiveProbeEventLog` SHA-256 integrity rules are preserved unchanged.
