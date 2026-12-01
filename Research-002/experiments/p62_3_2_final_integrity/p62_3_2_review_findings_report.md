# P62.3.2 Review Findings Audit Report

- **Base Commit (`origin/main`):** `a6b39941cd1a8d9f75c7bdecd2a4208bb1f0c72b`
- **Source PR:** PR #56 (P62.3.1 — Post-Merge Scientific Integrity & Code Review Follow-up)
- **Branch:** `fix/probe1-p6232-final-integrity`

## Summary of PR #56 CodeRabbit Findings

PR #56 merged with 4 CodeRabbit review comments. Each finding was independently verified against `origin/main` (`a6b39941cd1a8d9f75c7bdecd2a4208bb1f0c72b`) and resolved in P62.3.2:

| # | Target File | Original Finding | Verification on `main` | Resolution |
|---|---|---|---|---|
| 1 | `Research-002/src/world_model_vnext/active_probing.py` | Parallel legacy compliance path (`kc_est[i]`, `kc_identifiable[i]`, `raw_kc`, `kc_sigma[i]`) did not require `has_prev_step`, allowing partial priors (e.g. `prev_shear_forces` without `prev_measured_deformations` or `prev_displacements`) to compute an incremental stiffness and set `kc_identifiable[i] = True` while `compliance_results[i]` returned `UNIDENTIFIABLE`. | **Confirmed valid** (lines 1601–1611). `delta_def_mag` and `delta_fs_mag` were evaluated without `has_prev_step`. | Gated the incremental branch in `estimate_tangential_path()` on `has_prev_step` (`if has_prev_step and delta_def_mag >= MIN_DEFORMATION_DELTA_MM and delta_fs_mag >= MIN_SHEAR_DELTA_N:`). Missing/partial priors now retain `nominal_compliance`, `kc_identifiable[i] = False`, and `kc_sigma[i] = 1.0`. |
| 2 | `Research-002/src/world_model_vnext/contact_tokens.py` | `ContactToken.from_dict()` defaulted omitted `coordinate_frame` to `CoordinateFrame.OBJECT_ORIGIN` whenever `gv == GeometryValidity.VALID_MEASURED`, even for a zero `[0.0, 0.0, 0.0]` contact position, diverging from `ContactToken.__post_init__()`. | **Confirmed valid** (lines 245–248). `from_dict()` bypassed `__post_init__`'s non-zero check. | Updated `from_dict()` to pass `None` when `has_pos` is `True` and `coordinate_frame` is omitted, delegating defaulting to `ContactToken.__post_init__()`. |
| 3 | `Research-002/experiments/p62_3_1_review_followup/p62_3_1_review_findings_audit.md` | Finding A2 (line 15) described nonlinear compliance outcomes as returning `IDENTIFIED` rather than distinguishing measured deformation vs. commanded displacement fallback. | **Confirmed valid** (line 15). | Clarified A2 to distinguish `PARTIALLY_IDENTIFIABLE` (for measured deformation) vs. `PRIOR_OR_FALLBACK` (for commanded displacement fallback). |
| 4 | `Research-002/experiments/p62_3_1_review_followup/p62_3_1_regression_validation_report.md` | Line 19 overstated regression coverage by claiming zero regressions broadly. | **Confirmed valid** (line 19). | Narrowed the statement to report that the identical test runs observed no additional failing tests, without claiming zero regressions in untested behavior. |
