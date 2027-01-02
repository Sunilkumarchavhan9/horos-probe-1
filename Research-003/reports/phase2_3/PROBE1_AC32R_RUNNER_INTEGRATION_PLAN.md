# HOROS PROBE-1 — AC.32R Runner Integration Plan

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`** *(plan only — live runner NOT modified)*

## 1. Current Architecture (Verified Read-Only)
- **Controller registry:** `Research-003/src/probe1_world_model/phase21_episode_collector.py`
  - Lines `69–75`: `ALLOWED_CONTROLLER_VERSIONS = (CONTROLLER_VERSION_V1, CONTROLLER_VERSION_V2, CONTROLLER_VERSION_V2_1)`.
  - Line `91`: `resolve_controller_provenance(controller_version)` checks source path and SHA-256.
  - Lines `127–148`: controller factory instantiates V1, V2, or V2.1 (fails closed on unknown version).
- **Single-episode diagnostic runner:** `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py`
  - Lines `275–282`: manifest controller check (allows explicit diagnostic override only for `probe1_controller_v2_1` when flag is set).
  - Lines `335–343`: validates `controller_version in ALLOWED_CONTROLLER_VERSIONS` and accepts optional `diagnostic_payload_out` (ephemeral `/tmp` handoff).
  - Lines `659–665`: calls `validate_ephemeral_payload_path()` when `diagnostic_mode=True`.
- **Modal RPC transport:** `modal_sim_app.py` (AC.31C verified live in AC.31: `1,462,969 B` → `204,821 B` zlib, both SHA-256 verified).

## 2. Minimal, Isolated Integration Strategy (Do Not Execute Yet)
1. **Explicit new version identifier:** add `CONTROLLER_VERSION_AC32_DIAG = "probe1_contact_touch_diagnostic_ac32_v1.0"` strictly behind an explicit `diagnostic_mode=True` guard.
2. **Zero fallback:** reject unknown or mismatched controller versions; never fall back from AC.32 to V1/V2/V2.1 or vice versa.
3. **Provenance verification:** verify `franka_contact_touch_diagnostic_ac32.py` SHA-256 (`eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e`) before instantiating `FrankaContactTouchDiagnosticAC32`.
4. **Config-driven parameters:** load owner-approved values from a frozen, SHA-256-verified JSON config; fail closed if any of the 8 parameters is missing, non-finite, or marked `REQUIRES_ENGINEERING_APPROVAL`.
5. **Substep force handoff:** pass all `5` `500 Hz` `substep_contact_forces` norms from `IsaacLabFrankaBackend` into `ctrl.step(..., substep_force_norms_n=...)` so peak substep spikes abort immediately instead of waiting for `100 Hz` decimation.
6. **Preserve V1/V2/V2.1 paths untouched:** existing unit tests and regression checks must assert V1/V2/V2.1 behavior is byte-for-byte unchanged.
7. **Keep execution boundaries:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`, `retries=0`, ephemeral `/tmp` RPC bundle transport only.

## 3. Failure Conditions & Rollback Strategy
- **Fail closed before launch** on: missing `force_matrix_w`, unapproved config parameters, mismatched SHA-256, `diagnostic_mode=False`, or missing owner authorization.
- **Rollback:** revert the single controller-factory branch (or pass `--controller-version probe1_controller_v2_1`); because AC.32 lives in an isolated module, V1/V2/V2.1 remain unaffected.
