# PROBE-1 EXP-001 — Contact Validation Test Report

**Module:** `Research-003/src/probe1_3d/scientific_qualification.py`  
**Test Suite:** `Research-003/tests/test_scientific_qualification_and_geometry.py`  

---

## 1. Real Contact Validation Rules

- **Never infer contact from controller mode:** Contact is evaluated strictly from `observables/contact_net_force_n` with `label_availability["contact_labels"] == "AVAILABLE"` and finite values.
- **Threshold & Persistence:** Requires `||F|| >= contact_force_threshold_n` (`0.5 N`) for at least `min_contact_persistence_frames` consecutive frames.
- **Free-Air Sanity:** Early `approach` frames must satisfy `||F|| <= free_air_force_max_n` (`0.5 N`).
- **Transition Consistency:**
  - Flags `false_controller_contact_without_measured_force` if controller mode `2` (`contact`) occurs without measured force `>= 0.5 N`.
  - Flags `measured_contact_without_controller_transition` if persistent measured contact occurs without transitioning into `contact`, `insertion`, or `recovery`.
  - Flags `invalid_or_missing_contact_episodes` if sensor data is `UNAVAILABLE`, missing, or non-finite.

---

## 2. Regression Test Cases Verified

1. `test_insertion_qualified_dataset_is_not_recovery_qualified` — Valid measured contact + insertion passes insertion profile, fails recovery profile.
2. `test_recovery_qualified_dataset_is_not_insertion_qualified` — Recovery dataset passes recovery profile, fails insertion profile.
3. `test_zero_contact_dataset_fails_contact_validation` — Zero-contact dataset fails with `missing_real_contact`.
4. `test_false_controller_contact_without_measured_force_is_flagged` — Mode 2 with `0.0 N` force is flagged.
5. `test_measured_contact_without_controller_transition_is_flagged` — `2.0 N` contact without controller transition is flagged.
6. `test_unavailable_contact_sensor_data_is_flagged` — `UNAVAILABLE` sensor data is flagged.
