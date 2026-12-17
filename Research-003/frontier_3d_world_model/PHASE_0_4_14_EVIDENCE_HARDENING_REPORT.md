# HOROS PROBE-1 — Phase 0.4.14 Evidence Hardening & Failure-Safety Report

**Date:** 2026-12-17  
**Branch:** `research/probe1-phase0-4-14-evidence-hardening`  
**Base `main` Commit:** `8748ccd6c19e9e3a282d617f2b6bbdb8fd4dde26` (PR #155 merged)  
**Final Status:** **`READY_FOR_FOUNDER_BILLING_VERIFICATION_AND_AUTHORIZATION`**  
**GPUs Provisioned / Cloud Expenditure:** `0` / `$0.00`

---

## 1. Exact Defects Found & Root-Cause Analysis
1. **Qualification Success Inferred from SHA-256 Only (`run_brev_r580_physics_only.py`):**
   - `_run_physics_only()` previously ignored `runner_returncode`, and `_collect_and_verify_artifacts()` only checked `verify_report_against_detached_manifest()`. A report with `"overall_status": "FAIL"` or missing physics checks could pass if its SHA-256 manifest matched.
2. **Physics-Only Outcome Conflated with Full 11-Point Qualification (`run_phase03g_qualification.py`, `phase03g_qualification.py`):**
   - `--physics-only` previously exited `1` even when all 8 required physics checks passed, because checks `04` and `10` are intentionally `NOT_VERIFIED`, encouraging orchestration to ignore the runner's exit code.
3. **Partial Provisioning Cleanup Gap (`phase0410_budget_guard.py`, `run_brev_r580_physics_only.py`):**
   - If `brev create` timed out or failed after creating an instance but before returning an identity, `execute_stage_ac_with_guards()` saw `instance_name=None` and skipped cleanup. Also, cleanup exceptions were not caught in `finally:` and pre-existing instances were not checked before `brev create`.

---

## 2. Implementation Changes & Qualification Semantics
- **Explicit Physics-Only Semantics (`phase03g_qualification.py`, `run_phase03g_qualification.py`):**
  - Added `evaluate_physics_only_status()` and `validate_physics_only_qualification_report()`.
  - Requires `01_modal_gpu_allocation_and_identity`, `02_nvidia_driver_and_cuda`, `03_vulkan_device_enumeration`, `05_isaac_sim_startup`, `06_isaac_lab_compatibility`, `07_franka_scene_initialization`, `08_physics_stepping`, and `09_gravity_and_contact_measurable` to be `PASS`.
  - Permits only `04_rtx_rendering_capability` and `10_camera_rgbd_frames` to be `NOT_VERIFIED`/`SKIPPED`.
  - Emits `execution_mode: "physics_only"`, `physics_only_status: "PASS"|"FAIL"`, and `overall_status: "NOT_VERIFIED"` (when `04`/`10` remain unverified). Validates `phase`, `job_id`, freshness (`expected_started_after_utc`), zero `reason`/`shutdown_error`, and detached SHA-256 manifest.
  - `--physics-only` runner now exits `0` iff `physics_only_status == "PASS"` and manifest verification passes; `_run_physics_only()` fails closed on any nonzero exit code.
- **Partial Provisioning & Cleanup Safety (`phase0410_budget_guard.py`, `run_brev_r580_physics_only.py`):**
  - Pre-provisioning `brev ls` check raises `PreexistingInstanceError` if `instance_name` already exists (refusing to overwrite or delete unrelated instances).
  - `execute_stage_ac_with_guards()` tracks `provisioning_attempted` and `planned_instance_name`: if provisioning fails/times out mid-flight, cleanup still targets `planned_instance_name` (unless `PreexistingInstanceError`), catches cleanup exceptions, and marks `FAIL_CLEANUP_INCOMPLETE` if deletion is unverified or `brev ls` still lists the instance.

---

## 3. Offline Test & Verification Results (`$0.00` Spent, `0` GPUs Provisioned)
- **`Research-003/tests` (including `test_phase0414_evidence_hardening.py` & updated `test_phase0413_orchestration.py`):** **233 passed, 3 skipped in 21.69s** (0 failures).
- **`Research-003` `compileall`:** Passed.
- **`Research-002/tests/test_exp3b_lr_schedule.py`:** **5 passed**.
- **`run_brev_r580_physics_only.py` dry-run:** Returned `DRY_RUN_ONLY`, `gpu_provisioned: false`, `cloud_spend_usd: 0.0`.

---

## 4. Remaining Limitations
- Live R580 driver installation (`580.65.06 <= version < 581.0.0`), Isaac Sim `5.1.0` `--physics-only` execution, and Brev account billing/credits remain unverified until founder billing verification and explicit authorization.
- If the local parent process receives `SIGKILL` (`kill -9`) or loses power, Python's `finally:` cannot run; manual `brev delete <instance> && brev ls` recovery is required.
