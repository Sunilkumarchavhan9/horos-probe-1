# P64.1 — Two-Phase Active Probe Architecture

```
[PhysicalConditionConfig] (constant / step / ramp; verified mu & mass)
          │
          ▼
[SafeProbeSession] (INITIALIZED -> PROBING)
   ├─ validate_probe_action (5D finite)
   ├─ validate_force_limits (Fn <= 20 N/finger, Ft <= 15 N)
   └─ record_probe_step -> tracks probe_contaminated (slip >= 1e-4 m/s)
          │
          ▼  commit_decision(t_dec < t_challenge_start, t_dec < t_slip)
[FrozenDecisionRecord] (immutable dataclass, read-only arrays, record_sha256)
          │
          ▼  verify_integrity() == True
[HeldOutChallengeRecorder] -> [ChallengeOutcomeRecord] (separate from prediction)
          │
          ▼
[ActiveProbeEventLog] (append-only, horos_active_probe_dataset_v1.0)
```

- **Isolation Guarantee:** `FrozenDecisionRecord` contains zero challenge outcome fields and freezes `observation_history` / `action_history` with `writeable = False` and SHA-256 verification before `HeldOutChallengeRecorder` can run.
