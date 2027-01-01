# HOROS PROBE-1 — AC.29 Shutdown Handling Correction & Diagnostic Artifact Retention

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch / Starting HEAD:** `research/probe1-p23-live-isaac-qualification` / `f82eaa30ef743403d0d0f1b3af247e3bc4ec4fc0`  
**Mode:** Strictly offline local engineering + testing (**no** Modal/GPU/Isaac Sim launch, **no** commit/push)

## 1. Executive Summary
Resolved both engineering gaps identified in AC.28:
1. **`SHUTDOWN_INCOMPLETE` classification fixed** in `phase23ac8_qualification_spec.py`: recognized as an honest shutdown state while explicitly recording `shutdown_lifecycle_complete = False` (never classified as graceful/successful).
2. **Diagnostic-only artifact retention implemented** in `phase23ac29_diagnostic_artifact.py`: atomic local JSON write + readback integrity verification with distinct `PAYLOAD_GENERATED`, `ARTIFACT_RETURNED`, and `ARTIFACT_INTEGRITY_VERIFIED` outcomes, strict `TRAINING_PERMITTED=0` / `PERSISTENCE_ENABLED=0` / `allow_diagnostic_artifact_return=True` guards, and hard rejection of production `/datasets/` paths.

## 2. Files Modified / Added
1. `Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py` (`+7 / -3`)
   - Recognizes `"SHUTDOWN_INCOMPLETE"` in `shutdown_honestly_classified`.
   - Adds `shutdown_lifecycle_complete = (shutdown_mode == "GRACEFUL")` and `shutdown_mode` to `data_integrity`.
2. `Research-003/src/probe1_world_model/phase23ac29_diagnostic_artifact.py` (new)
   - `verify_diagnostic_payload_integrity()` & `retain_diagnostic_artifact()`.
   - Validates schema (`v1.0`/`v1.1`), `episode_id`, finiteness (rejects NaN/Inf), timestamp monotonicity, duplicate `control_step_idx`, 7-DoF vector dims/types, and canonical SHA-256 round-trip.
3. `Research-003/tests/test_phase23ac29_shutdown_and_artifacts.py` (new, 7 tests)
   - Covers `GRACEFUL`, `SHUTDOWN_INCOMPLETE`, telemetry-incomplete + shutdown-incomplete, unknown shutdown mode fail-closed, artifact round-trip with distinct outcomes, authorization & `/datasets/` isolation guards, and NaN/dup/timestamp/schema/SHA failure detection.
- **`phase23p_single_episode_collector.py` left untouched.**

## 3. Regression Test Results
- Focused AC.9–AC.15 + AC.29 suite: **`66 passed in 5.57s`** (`0 failed`, `0 skipped`).
- Full `Research-003` suite: **`628 passed, 8 skipped in 53.94s`** (`0 failed`, `+7` vs prior `621 passed, 8 skipped` baseline).

## 4. Safety & Scientific Boundaries Preserved
- `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`.
- All 7 owner-approval safety thresholds remain `None / REQUIRES_OWNER_APPROVAL`.
- Zero controller, geometry, physics, or historical-artifact changes.
- Contact-force sensing under load remains **unvalidated** (AC.27 stopped `15.765 mm` above the `0.035 m` rim).

## 5. Recommended Next Experiment (NOT Started)
- Owner reviews & approves committing AC.29 (if desired) and separately authorizes **one controlled contact diagnostic** reaching `z ≈ 0.035 m` with diagnostic-only artifact retention enabled so full `500 Hz` `force_matrix_w` telemetry can be inspected and SHA-256 verified locally.
