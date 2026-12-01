# P62.3.2 Known Limitations

1. **Incremental Compliance Scope:** Two-point incremental stiffness (`kc_est` / `compliance_results`) remains a linear two-step secant estimate without statistical standard errors (`uncertainty=None` on `PhysicalEstimate`, requiring `>= 3` steps for OLS SE).
2. **Commanded-Displacement Fallback:** When `measured_deformations` is absent and both commanded priors (`prev_shear_forces`, `prev_displacements`) are supplied, `compliance_results[i]` reports `IdentificationStatus.PRIOR_OR_FALLBACK` because commanded displacement is not a direct measurement of pad deformation; legacy `compliance_identifiable[i]` remains `True` for backward compatibility.
3. **Zero-Position Ambiguity:** A `[0.0, 0.0, 0.0]` `contact_position` with `VALID_MEASURED` and omitted `coordinate_frame` is treated as `CoordinateFrame.UNKNOWN` (placeholder-safe default) unless `coordinate_frame` is explicitly provided.
4. **No Empirical Hardware / Dataset Training Validation:** All P62.3.2 checks are deterministic unit and regression tests; physical accuracy on real robot hardware or held-out datasets is not established here (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`).
