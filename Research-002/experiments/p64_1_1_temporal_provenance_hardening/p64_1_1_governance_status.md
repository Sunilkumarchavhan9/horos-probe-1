# P64.1.1 — Governance Status & Limitations

**Preserved Governance Locks:**
- `TRAINING_PERMITTED = 0`
- `EXECUTION_AUTHORIZED = 0`
- `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`
- `FINAL_HOLDOUT_EVALUATION = BLOCKED`
- `HCTT-N = BLOCKED` (`NOT_FROZEN`)
- `GR00T-G1 = BLOCKED`
- `P64-DIR`, `P64-REG`, `P64-EXEC`, and `D-01` through `D-07` remain `PENDING_HUMAN_SIGN_OFF`

**Remaining Engineering Limitations:**
1. `CompliantPreLiftContactEnv` does not yet natively implement continuous friction ramps (`env_native_supported = False` for `ramp`).
2. Closed-loop `P0`/`P1` probe and challenge policies remain unimplemented pending `P64-DIR`, `P64-REG`, and `P64-EXEC` sign-off.
3. Physical simulator qualification and `generator_cluster_id`-level independence on real rollouts remain untested until authorized execution.
