# HOROS PROBE-1 — AC.34 Owner Authorization Manifest Specification

**Date:** 2027-01-02  
**Status:** Specification only — **NO authorization active** (`TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`).

## Required Cryptographic Bindings
Every live run requires a **separate, single-use** authorization manifest bound to:
- `scope`: `"LIFECYCLE_ONLY"` **or** `"CONTACT_QUALIFICATION"` *(mutually exclusive)*
- `git_head`: exact commit SHA (`03f726194a9dbdbc606efef643f758d95ce4ac9c` at AC.34 baseline)
- `source_hashes`: SHA-256 of `phase21_episode_collector.py`, `phase23p_single_episode_collector.py`, `franka_contact_touch_diagnostic_ac32s.py`, `phase23ac29_diagnostic_artifact.py`, `phase23ac33_offline_harness.py`
- `config_sha256`: canonical SHA-256 of the exact frozen config JSON
- `diagnostic_id`: unique single-run identifier
- `simulator_image`: `im-wL9XuJayzChwRHFFcTmd43`
- `gpu_allocation`: `1 × NVIDIA L40S`
- `execution_timeout_s`, `startup_timeout_s`, `shutdown_timeout_s`, `retries` (`0`)
- `spend_guard_usd`: client-side estimate guard (with explicit billing-risk acknowledgement)
- `artifact_transport`: `"modal_rpc_zlib_b64_v1"` (or `"none"` for lifecycle-only)
- `controls`: `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0` (until verified)

## Invalidation Rule
Changing **any** bound source hash, `config_sha256`, `git_head`, `simulator_image`, or `scope` automatically invalidates the authorization. Single-run tokens expire immediately after one execution attempt.
