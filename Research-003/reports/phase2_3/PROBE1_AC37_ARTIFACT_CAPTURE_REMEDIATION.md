# HOROS PROBE-1 — AC.37 Artifact Capture Remediation

**Date:** 2027-01-02  
**Module:** `Research-003/src/probe1_world_model/phase23ac37_pre_shutdown_capture.py` (SHA-256 `69A6FB6D8D5E382E7555893B0392EC64744CC97D9F3794C5FDEF0D7F172B57BF`)  
**Tests:** `Research-003/tests/test_phase23ac37_pre_shutdown_capture.py` (SHA-256 `DC3DD3150DE1DECA56D0C767DA2DE495F8674A8DD14EB7A4643F3C5691D8EC60`)

## Root Cause Addressed
`phase23p_single_episode_collector.py` previously called `retain_diagnostic_artifact()` **after** `active_backend.shutdown()`. Under owner-thread `sim_app.close()`, early inner-process exit (`AC.36` `report: null`) would lose unserialized telemetry.

## Guarantees Implemented & Tested
1. Atomic write (`*.tmp` + `flush()` + `os.fsync()` + `os.replace()`) **before** `shutdown_fn()`.
2. Canonical SHA-256 computed and embedded **before** close.
3. Pre-close marker (`AC37_PRE_CLOSE_ARTIFACT:...`) emitted and flushed to outer supervisor.
4. `shutdown_fn()` **always** runs in `finally:` even if serialization fails.
5. `reconcile_outer_supervisor_outcome()` independently verifies artifact SHA-256, `process_returncode == 0`, and `container_terminated == True` without requiring post-close JSON.
6. Missing, corrupt, nonzero exit, or unterminated container always returns `qualification_evidence_complete = False`.
