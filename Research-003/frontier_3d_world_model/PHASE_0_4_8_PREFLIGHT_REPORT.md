# HOROS PROBE-1 — Phase 0.4.8 Preflight Report

**Date:** 2026-12-16  
**Workflow Module:** `Research-003/src/probe1_3d/phase048_r580_validation.py` (reusing `brev_runtime_preflight.py` & `runtime_preflight.py`)

---

## 1. Fail-Closed Classification States
- `HOST_AVAILABLE` / `PREFLIGHT_PASSED`: Native Linux Ubuntu 22.04 `x86_64`, `glibc >= 2.35`, `nvidia` kmod loaded, `580.65.06 <= driver < 581.0.0`, RT-capable GPU (`>= 16384 MiB`), `>= 32 GiB` RAM, `>= 50 GiB` disk, Docker + `nvidia` runtime, writable persistent dir, and Vulkan (when not skipped on bare host).
- `HOST_UNAVAILABLE`: Target host unreachable or absent.
- `DRIVER_MISMATCH`: Driver missing, `< 580.65.06`, or `>= 581.0.0` (e.g., `595.112.13`, `620.70.10`).
- `PREFLIGHT_FAILED`: Non-driver blocker (missing GPU, gVisor kernel, missing `nvidia` kmod, insufficient RAM/disk, missing Docker/Vulkan).
- `NOT_VERIFIED`: Preflight or live physics-only stage not yet executed.

---

## 2. Current Live Host Preflight Status
- **Live R580 Native Linux Host:** **`NOT_VERIFIED`** (no GPU instance provisioned in Phase 0.4.8).
- **Local Windows Workstation (`run_phase03g_qualification.py --physics-only` dry-run):** `BLOCKED_BY_APPROVAL` (correctly refuses live execution without `--execute` + all 5 human approvals; local host snapshot shows Windows AMD64 / driver `617.42` / RTX 4050 6 GB, rejected as expected).
- **Offline Regression Tests (`test_phase048_r580_validation.py`):** Verified R580 lower/upper bounds, pre/post-R580 rejection, missing driver/GPU detection, non-provisioning host-only mode, authorization gate, physics-only stop gate, and SHA-256 manifest verification.
