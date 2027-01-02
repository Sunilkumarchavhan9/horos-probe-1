# HOROS PROBE-1 — AC.33 Runner Integration Report

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_REVIEW`** *(live runner NOT modified)*

- **Isolated selection adapter:** `select_ac33_diagnostic_controller()` in `phase23ac33_offline_harness.py`.
- **Zero implicit fallback:** rejects `diagnostic_mode=False`, rejects any controller ID other than `probe1_ac33_ac32s_contact_touch_v1.0`, and rejects any AC.33 config containing any of the 14 `null` unapproved parameters.
- **Historical paths untouched:** `ALLOWED_CONTROLLER_VERSIONS` in `phase21_episode_collector.py` retains **only** V1, V2, and V2.1 (verified by test). `phase23p_single_episode_collector.py` and `modal_sim_app.py` were **not** modified.
- **Artifact transport preserved:** uses existing `encode_diagnostic_artifact_bundle()` and `receive_and_verify_diagnostic_artifact()` with `allow_diagnostic_artifact_return=True` (dual SHA-256 verification).
