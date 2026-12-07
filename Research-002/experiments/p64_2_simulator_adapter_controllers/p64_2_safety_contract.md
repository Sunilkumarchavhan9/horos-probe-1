# P64.2 Safety Contract

## 1. Enforced Thresholds (P64.0.1 & P64.1 Aligned)

- **Normal force limit:** `MAX_PROBE_NORMAL_FORCE_N = 20.0` N (`max(|state[12:16]|) <= 20.0`).
- **Shear force limit:** `MAX_PROBE_SHEAR_FORCE_N = 15.0` N (`max(|finger_shear_forces_n|) <= 15.0`).
- **Observable slip threshold:** `OBSERVABLE_SLIP_THRESHOLD_MPS = 1.0e-4` m/s (`max(|state[16:20]|) >= 1.0e-4`).
- **5D action bounds:** `action[:4] in [-2.0, 2.0]` mm, `action[4] in [-2.0, 5.0]` mm, finite `np.float32` shape `(5,)`.

## 2. Stop-on-Violation & Contamination Semantics

- If normal force exceeds `20.0 N`, shear force exceeds `15.0 N`, or observable slip `>= 1.0e-4 m/s` is detected during `select_action()`:
  1. `controller.stopped` is set to `True` and `controller.halt_reason` records the exact violation.
  2. If observable slip occurred, `controller.probe_contaminated` is set to `True` and `controller.first_slip_timestamp` records the timestamp.
  3. `ContractViolationError` is raised immediately; all subsequent `select_action()` calls on the stopped controller are rejected.
