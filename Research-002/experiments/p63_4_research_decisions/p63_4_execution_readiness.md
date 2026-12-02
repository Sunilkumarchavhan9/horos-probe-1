# HOROS PROBE-1 — P63.4 Execution Readiness Assessment

**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. Prerequisites Before Any Authorized Training (Stage 4)

1. **Human Sign-Off on `D-01`–`D-07`:** Explicit approval of Track A (`HCTT-256`) first, `D-02` Macro-F1 gate, `D-03` mass conditioning, and `D-04` objective (`4-term` vs `3-term` ablation).
2. **Dataset Qualification (`HCTT-256`):** Verify `stage3_production` (`700/100/100/100` split) + `prelift_long` compatibility via `HCTTTemporalDataset` + `AuditTargetLoader` with zero overlap with `final_holdout/`.
3. **Private Blind Holdout Generation (`NEW_HOLDOUT_GENERATION`):** Must be separately authorized (`N = 240` episodes, Ed25519 signed manifest, `DurableHoldoutLock`) before Stage 4.3 evaluation.
4. **Formal Authorization Token:** Explicit user directive unlocking `TRAINING_PERMITTED = 1` and `EXECUTION_AUTHORIZED = 1` in `runner.py`.

## 2. Readiness Verdict

- **Software & Security Infrastructure:** Ready (`HCTTWorldModel`, `HCTTNWorldModel`, `HCTTReadOnlyEvaluator`, `HCTTNReadOnlyEvaluator`, `HCTTNBenchmarkRunner`, `DurableHoldoutLock`, quarantine guards).
- **Scientific & Governance Authorization:** **LOCKED (`TRAINING_PERMITTED = 0`)** pending human sign-off on `D-01`–`D-07`.
