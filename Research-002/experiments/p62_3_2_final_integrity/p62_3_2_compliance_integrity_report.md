# P62.3.2 Compliance Legacy-Field Integrity Report

## Root Cause

In `Research-002/src/world_model_vnext/active_probing.py` (`ActivePhysicalProbingEstimator.estimate_tangential_path`), `has_prev_step` is defined as:

```python
uses_measured_def = measured_deformations is not None
has_measured_priors = uses_measured_def and (prev_shear_forces is not None) and (prev_measured_deformations is not None)
has_fallback_priors = (not uses_measured_def) and (prev_shear_forces is not None) and (prev_displacements is not None)
has_prev_step = has_measured_priors or has_fallback_priors
```

Previously, the legacy compliance fields (`raw_kc`, `kc_est[i]`, `kc_identifiable[i]`, `kc_sigma[i]`) were guarded only by `delta_def_mag >= MIN_DEFORMATION_DELTA_MM and delta_fs_mag >= MIN_SHEAR_DELTA_N`, without checking `has_prev_step`. Consequently, when `prev_shear_forces` was supplied without `prev_measured_deformations` (or without `prev_displacements` in fallback mode), `delta_def_mag` fell back to the current step magnitude and `kc_est[i]` / `kc_identifiable[i]` reported a calculated stiffness and `True`, while `compliance_results[i]` returned `IdentificationStatus.UNIDENTIFIABLE`.

## Fix Applied

`estimate_tangential_path()` now requires `has_prev_step` in the legacy branch:

```python
if has_prev_step and delta_def_mag >= MIN_DEFORMATION_DELTA_MM and delta_fs_mag >= MIN_SHEAR_DELTA_N:
    raw_kc = float(delta_fs_mag / delta_def_mag)
    kc_est[i] = float(np.clip(raw_kc, 0.01, 1000.0))
    kc_identifiable[i] = True
    base_kc_sigma = 0.05 if uses_measured_def else 0.30
    kc_sigma[i] = float(np.clip(base_kc_sigma / (1.0 + delta_def_mag * 2.0), 0.02, 0.50))
else:
    raw_kc = float(self.nominal_compliance)
    kc_est[i] = float(self.nominal_compliance)
    kc_identifiable[i] = False
    kc_sigma[i] = 1.0
```

## Verification

Verified in `Research-002/tests/test_p62_3_2_final_integrity.py` (`TestP6232ComplianceLegacyConsistency`):
- Complete measured priors (`prev_shear_forces` + `prev_measured_deformations`) -> `compliance_identifiable[0] == True`, `compliance_results[0].status == IDENTIFIED`, matching stiffness value.
- Partial measured priors (`prev_shear_forces` only, `prev_measured_deformations` only, or both missing) -> `compliance_identifiable[0] == False`, `local_compliances[0] == nominal_compliance`, `compliance_uncertainties[0] == 1.0`, `compliance_results[0].status == UNIDENTIFIABLE`.
- Complete commanded priors -> `compliance_identifiable[0] == True`, `compliance_results[0].status == PRIOR_OR_FALLBACK`.
- Partial commanded priors or single-snapshot calls -> `compliance_identifiable[0] == False`, `local_compliances[0] == nominal_compliance`, `compliance_results[0].status == UNIDENTIFIABLE`.
