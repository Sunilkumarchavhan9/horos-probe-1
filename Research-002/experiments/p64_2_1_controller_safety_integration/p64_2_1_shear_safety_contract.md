# P64.2.1 Fail-Closed Shear-Force Safety Contract

## 1. Per-Finger Resultant Tangential Force Mapping

`CompliantPreLiftContactEnv` represents tangential contact force per finger in two components (`finger_ft` shape `(4, 2)`). `compute_finger_shear_magnitudes(finger_ft)` computes the resultant tangential force magnitude per finger:

```text
ft_mag[i] = sqrt(finger_ft[i, 0]^2 + finger_ft[i, 1]^2),  for i in {0, 1, 2, 3}
max_shear_force_n = max(ft_mag)
```

## 2. Fail-Closed Enforcement

- `finger_ft` is mandatory in `ProbeSafetyValidator.check_state_safety(state, finger_ft)` and in `BaseProbeController.select_action(...)`.
- Omitting `finger_ft`, passing `None`, passing a shape other than `(4, 2)`, or passing `NaN`/`Inf` immediately sets `controller.stopped = True`, records `controller.halt_reason`, and raises `ContractViolationError`.
- Preserved registered thresholds:
  - Normal force limit: `MAX_PROBE_NORMAL_FORCE_N = 20.0` N
  - Shear force limit: `MAX_PROBE_SHEAR_FORCE_N = 15.0` N (`ft_mag <= 15.0` allowed; `> 15.0` stops controller)
  - Observable slip threshold: `OBSERVABLE_SLIP_THRESHOLD_MPS = 1.0e-4` m/s
