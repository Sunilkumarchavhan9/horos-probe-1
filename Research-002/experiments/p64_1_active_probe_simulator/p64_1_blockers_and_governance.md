# P64.1 — Blockers & Governance Status

**Base Commit:** `1b45c302c9be2735abbb621412346bc47fd60c03` (`origin/main`)

## 1. Preserved Governance Restrictions

- `TRAINING_PERMITTED = 0`
- `EXECUTION_AUTHORIZED = 0`
- `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`
- `FINAL_HOLDOUT_EVALUATION = BLOCKED`
- `HCTT-N = BLOCKED` (`NOT_FROZEN`)
- `GR00T-G1 = BLOCKED`
- `P64-DIR`, `P64-REG`, `P64-EXEC`, and `D-01` through `D-07` remain `PENDING_HUMAN_SIGN_OFF`

## 2. Remaining Engineering & Scientific Blockers Before Execution

1. **Human Approval Dependency:** `P64-DIR` and `P64-REG` (from P64.0.1) and `P64-EXEC` must be approved by the research lead before any simulator rollout or dataset generation.
2. **Native Friction-Ramp Extension:** `CompliantPreLiftContactEnv` does not yet implement continuous friction ramps (`env_native_supported = False` for `ramp`).
3. **Probe & Challenge Policy Implementation:** Actual `P0` / `P1` closed-loop probe controllers and held-out challenge action profiles are deferred to an authorized rollout milestone after human sign-off.
4. **Source-Cluster Independence:** Future dataset generation must populate `generator_cluster_id` accurately so `statistical_bootstrap.py` resamples independent physical clusters rather than assuming distinct `seed`s imply full independence.
