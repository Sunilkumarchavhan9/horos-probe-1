# HOROS PROBE-1 — Phase 0.3E Validation Specification

**Authoritative Module:** `Research-003/src/probe1_3d/runtime_qualification.py`

---

## 1. Stage Status Contract

Every qualification stage returns a `StageResult`:
- `PASS`: Stage executed and met all quantitative acceptance criteria.
- `FAIL`: Stage executed and violated one or more acceptance criteria.
- `NOT_VERIFIED`: Stage was not executed (e.g., dry-run mode or missing live simulator).

## 2. Overall Acceptance Criteria (`evaluate_qualification_acceptance`)

- `QUALIFICATION_PASSED` (`acceptance_criteria_met = True`): **All 6 stages** equal `PASS`.
- `QUALIFICATION_FAILED` (`acceptance_criteria_met = False`): Any stage equals `FAIL`.
- `NOT_VERIFIED` (`acceptance_criteria_met = False`): Zero `FAIL` stages, at least one `NOT_VERIFIED` stage.

## 3. Contact Interaction Acceptance (`evaluate_contact_interaction_evidence`)

- Missing `net_forces_w` -> `NOT_VERIFIED`.
- Wrong shape, `NaN`/`Inf` values, or `max(||net_forces_w||) < 1e-3` N -> `FAIL`.
- Valid finite non-zero `net_forces_w` (and `force_matrix_w` if provided) -> `PASS`.

## 4. Structured Report Schema (`phase03e_qualification_report.json`)

Top-level keys (secret-redacted via `redact_secrets`):
- `overall_status`
- `acceptance_criteria_met`
- `task_trajectories_recorded` (always `0` during qualification)
- `blocking_reasons`
- `generated_at_utc`
- `stages` (mapping of all 6 stage names to `{stage, status, reason, details}`)
- `runtime_attestation`
