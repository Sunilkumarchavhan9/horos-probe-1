# HOROS PROBE-1 — P62.3 Estimator Implementation Report

## 1. Files Modified & Created

- Modified:
  - `Research-002/src/world_model_vnext/active_probing.py`
  - `Research-002/src/world_model_vnext/contact_tokens.py`
  - `Research-002/src/world_model_vnext/__init__.py`
- Created:
  - `Research-002/tests/test_p62_3_physical_identifiability.py`
  - `Research-002/experiments/p62_3_physical_identifiability/` (5 scientific reports)

## 2. Contract & API Changes

1. **Common Output Contract (`active_probing.py`):**
   - Added `IdentificationStatus`, `PhysicalEstimate`, and `InertiaIdentificationResult` exposing `value`, `unit`, `status`, `uncertainty`, `uncertainty_note`, `observation_count`, `assumptions`, `validity_checks`, and `rejection_reason`.
2. **Dedicated Identification Methods (`ActivePhysicalProbingEstimator`):**
   - `identify_friction(...)` — synchronized history + sticking-to-slip transition verification.
   - `identify_compliance(...)` — multi-step incremental stiffness OLS with linearity check and measured vs. commanded provenance.
   - `identify_mass(...)` — 3D Newton force-balance OLS with frame rotation, gravity validation, and external-force check.
   - `identify_inertia(...)` — 6-parameter Euler rigid-body regressor with SVD rank/condition gating and eigenvalue/triangle-inequality validation.
3. **Backward-Compatible Path 1 & Path 2 Wrappers:**
   - `TangentialProbingResult` retains legacy fields for P62.1/P62.2 callers while adding `friction_results` and `compliance_results` (`List[PhysicalEstimate]`) that honestly mark single-snapshot compliance as `UNIDENTIFIABLE` and unverified slow sliding as `PARTIALLY_IDENTIFIABLE`.
   - `MicroLiftProbingResult` separates `mass_identifiable` from `inertia_identifiable` (always `False` without rotational excitation $\tau, \omega, \alpha$) and removes the fabricated $m(0.05)^2$ fallback when `lever_arms is None`.
4. **Geometry Validity & Coordinate Frames (`contact_tokens.py`):**
   - Added `GeometryValidity` and `CoordinateFrame` enums to `ContactToken` while preserving 21D (`v1.1.0`) and 18D (`v1.0.0`) vector layouts.
   - Fixed `ContactToken.to_dict(schema_version="1.0.0")` / `from_dict()` so legacy `1.0.0` payloads without `contact_position` always deserialize as `MISSING` / `UNKNOWN`.
   - Added `transform_contact_position(...)` and `extract_com_relative_lever_arms_m(...)`.
