# HOROS PROBE-1 — P62.3.1 Implementation Report

## 1. Scope & Files Changed

- `Research-002/src/world_model_vnext/active_probing.py`
- `Research-002/src/world_model_vnext/contact_tokens.py`
- `Research-002/tests/test_p62_3_physical_identifiability.py`
- `Research-002/tests/test_p62_3_1_review_followup.py`

## 2. Key Scientific Integrity Corrections

1. **Friction Transition & Provenance (`identify_friction`, `estimate_tangential_path`):**
   - Enforced uninterrupted sticking immediately preceding candidate incipient slip (`v_mag[first_inc - 1] < 0.001` m/s), preventing gross-slip-to-slow-slip trajectories from being misclassified as static friction identification.
   - Required explicit finite strictly-increasing `timestamps_s` before returning `IDENTIFIED`.
   - Rejected negative/non-finite `force_noise_std_n` and unsupported 0D/>2D array ranks with `INVALID_MEASUREMENT`.
   - Restricted `friction_results` in `estimate_tangential_path` to `UNIDENTIFIABLE` when `slip_velocities` is absent (`None`), reserving `LOWER_BOUND` for measured sticking.
2. **Compliance Linearity & Prior Pairing (`identify_compliance`, `estimate_tangential_path`):**
   - Failed linearity checks ($R^2 < 0.70$) now return `PARTIALLY_IDENTIFIABLE` with explicit rejection reason instead of `IDENTIFIED`.
   - Enforced paired prior requirements (`prev_shear_forces` + `prev_measured_deformations` for measured; `prev_shear_forces` + `prev_displacements` for fallback) so absolute readings are never treated as increments.
   - Reported unclipped measured incremental ratios in `compliance_results`.
3. **Mass & Inertia Independence + Residual Gating (`identify_mass`, `identify_inertia`, `estimate_microlift_path`):**
   - Added force-balance residual validation (`3.5 * force_noise_std_n` or 15% relative / 0.25 N floor) in `identify_mass`, catching single-timestep unbalanced loads.
   - Decoupled `mass_identifiable` from `lever_arms` conditioning in `estimate_microlift_path` and stopped converting empty/missing `vertical_accelerations` into a synthesized `0.0` measurement.
   - Excluded inactive contact `NaN` values via `np.where` before batched summing and rejected contradictory non-identity rotations for `WORLD` frame.
   - Restricted `geometry_valid_mask` in `identify_inertia` strictly to `(N,)` or `(T, N)`, rejecting `(T, 1)` and malformed kinematic/torque shapes.
4. **Geometry & Coordinate Frame Hardening (`contact_tokens.py`):**
   - Preserved explicit `CoordinateFrame.UNKNOWN`, kept legacy metadata-free `[0, 0, 0]` dict payloads as `MISSING`, validated finite 3-vectors (`_validate_vec3`) and proper $SO(3)$ rotations (`_validate_so3` with $\det = +1$), and rejected unsupported schema versions, malformed position lists, and contradictory 18D/no-position metadata.
