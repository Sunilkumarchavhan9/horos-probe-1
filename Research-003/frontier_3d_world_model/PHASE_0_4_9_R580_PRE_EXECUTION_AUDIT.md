# HOROS PROBE-1 — Phase 0.4.9 R580 Pre-Execution Safety & Code Audit

**Date:** 2026-12-16  
**Base `main` Commit:** `2d59908a43bfc8077973f45eaa8e794e45c3fa33` (PR #149 and PR #150 merged)  
**Branch:** `research/probe1-phase0-4-9-r580-pre-execution-audit`  
**Audit Scope:** Offline code, driver-installation, and budget audit (`ZERO` GPUs provisioned, `$0.00` spent)

---

## 1. Code Audit Findings (by Severity)

| ID | Severity | File & Function | Finding | Status |
|---|---|---|---|---|
| **A-01** | **HIGH** | `Research-003/src/probe1_3d/phase048_r580_validation.py` (`should_proceed_to_operation_a`) & `Research-003/scripts/run_phase03g_qualification.py` (`main`) | `should_proceed_to_operation_a()` was **not wired** into `run_phase03g_qualification.py` AND required `"11_artifact_persistence_and_integrity"` inside `report["checks"]`, even though `run_phase03g_qualification.py` omits check 11 from `report["checks"]` and verifies it via the detached `.manifest.json`. A real `--physics-only` report would have been unusable as a gate input, and the CLI did not enforce `--physics-only-report` or `--approve-operation-a`. | **FIXED** in Phase 0.4.9: wired `--physics-only-report` + `--approve-operation-a` into `run_phase03g_qualification.py`, removed check 11 from `PHYSICS_ONLY_REQUIRED_PASS_CHECKS`, and added detached SHA-256 manifest verification (`verify_report_against_detached_manifest`) directly inside `should_proceed_to_operation_a()`. |
| **A-02** | **HIGH** | `Research-003/frontier_3d_world_model/PHASE_0_4_8_HOST_AVAILABILITY_REPORT.md` | Destructive purge `sudo apt-get purge -y "^nvidia-.*" "^libnvidia-.*"` can strip `nvidia-container-toolkit`, `libnvidia-container1`, and CUDA/NCCL packages on AWS DLAMI; Option B (`.run`) omitted `-m=kernel-open` / Secure Boot / incomplete-APT-cleanup safeguards. | **FIXED** in `PHASE_0_4_9_DRIVER_INSTALLATION_AUDIT.md` & `PHASE_0_4_9_CORRECTED_EXECUTION_PLAN.md` (narrowed package purge + explicit `nvidia-container-toolkit` verification). |
| **A-03** | **MEDIUM** | `Research-003/src/probe1_3d/phase03g_qualification.py` (`evaluate_eleven_point_runtime_evidence`) | Check key `01_modal_gpu_allocation_and_identity` hardcoded `"NVIDIA L40S allocated on Modal."` and rejected non-L40S RT GPUs (`NVIDIA L4`, `RTX 4090`). Running on AWS `g6.2xlarge` (L4) would fail check 01 and report misleading Modal wording. | **FIXED** in Phase 0.4.9: added `provider` parameter (`modal` vs `nvidia_brev`/native), accepting `L40S`/`L4`/`RTX 4090` and accurate provider description when `provider != "modal"`, while preserving the schema key `01_modal_gpu_allocation_and_identity` for backward compatibility. |
| **A-04** | **MEDIUM** | `Research-003/src/probe1_3d/runtime_preflight.py` (`_parse_ver_tuple`) | Used `re.match(r"^\s*(\d+(?:\.\d+)*)", ...)`, which accepted strings with trailing non-numeric garbage (e.g. `"580.65.06abc"`). | **FIXED** in Phase 0.4.9: switched to `re.fullmatch(r"\s*(\d+(?:\.\d+)*)\s*", ...)` so malformed strings fail closed as `None`. |
| **A-05** | **LOW** | `Research-003/frontier_3d_world_model/PHASE_0_4_8_R580_LIVE_VALIDATION_PLAN.md` | Budget feasibility: `45 minutes` wall-clock is too tight for cold `Dockerfile.isaaclab23` build (~25–30 min) + R580 driver install/reboot (~9 min) + boot (~8 min) + smoke (~5 min) = **~50 min** realistic time. | **DOCUMENTED** in `PHASE_0_4_9_BUDGET_FEASIBILITY_REPORT.md` (do not silently raise budget; request 60–75 min cap or split image cache). |

---

## 2. Ten-Point Verification Checklist Results
1. **R580 version comparison (`580.65.06 <= driver < 581.0.0`):** Verified (`580.65.06` pass, `580.65.05` fail, `581.0.0` fail, `595.112.13` fail, `620.70.10` fail).
2. **Missing/malformed driver fail-closed:** Verified (`None`, `""`, `"580.65"`, `"580.65.06abc"` all fail closed).
3. **Host-only non-provisioning:** Verified (`brev_runtime_preflight.py` and `run_non_provisioning_host_verification` make zero provisioning calls, `gpu_provisioned=False`, `cloud_spend_usd=0.0`).
4. **Execution path driver check:** Verified (`run_phase03g_qualification.py` calls `evaluate_runtime_compatibility()` before any live launch and does not pass `--/rtx/verifyDriverVersion/enabled=false` by default).
5. **Authorization gate bypass:** Verified (`HumanApprovalGate.require_all_live_approvals()` + `require_valid_eula_record()` block `--execute` unless all 5 flags + EULA timestamp + approver are provided).
6. **Physics-only failure stops Operation A:** Now **enforced in CLI** via `--physics-only-report` -> `should_proceed_to_operation_a()`.
7. **Operation A separate authorization:** Now **enforced in CLI** via `--approve-operation-a` when `--physics-only-report` is supplied.
8. **SHA-256 artifact verification:** Verified (`write_detached_sha256_manifest` + `verify_report_against_detached_manifest` enforced in both `run_phase03g_qualification.py` and `should_proceed_to_operation_a()`).
9. **Classification statuses:** Verified (`HOST_AVAILABLE`, `HOST_UNAVAILABLE`, `DRIVER_MISMATCH`, `PREFLIGHT_FAILED`, `PREFLIGHT_PASSED`, `NOT_VERIFIED`).
10. **Stale report rejection:** Verified (`_archive_existing_reports()` moves prior reports before child launch; missing child report writes `FAIL`).
