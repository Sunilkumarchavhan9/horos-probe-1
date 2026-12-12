# HOROS PROBE-1 — Phase 0.3A.2 / 0.3A.2.1 Review Closure Report

**Branch:** `research/probe1-phase0-3a2-preflight-integrity` (PR #114)  
**Base Commit:** `372e0a328b2e1d42b66236a05cefd7f0f217f083`

| # | Gap Addressed | Resolution | Evidence |
|---:|:---|:---|:---|
| 1 | `ISAACLAB_GIT_COMMIT` env-var bypass | Removed env var; `runtime_preflight.py` runs `git -C <isaaclab_repo_path> rev-parse HEAD` directly against `37ddf626871758333d6ed89cf64ad702aef127d0` | `runtime_preflight.py::_read_isaaclab_git_commit` |
| 2 | Git repository boundary (`nested dir` bypass) | Added `git rev-parse --show-toplevel` check requiring resolved repository root == supplied directory; rejects plain directories nested inside another Git repo | `test_actual_isaaclab_git_checkout_verification` |
| 3 | GPU capability gate (VRAM-only insufficient) | Collected GPU model via `nvidia-smi`; explicitly rejects `A100`, `H100`, and unknown GPUs even with 80 GB VRAM; retains `RTX 4090` and `L40S` | `runtime_preflight.py::_is_rt_capable_gpu`, `test_runtime_preflight_rejects_non_rt_and_unknown_gpus` |
| 4 | RAM unit ambiguity | Explicit `system_ram_gib` (`kib / 1024^2`) compared against `MIN_SYSTEM_RAM_GIB = 32.0` (`31.99 GiB` blocked, `32.00 GiB` passes) | `runtime_preflight.py::_read_system_ram_gib` |
| 5 | Incomplete `SO(3)` check (`det == 1` only) | Added `R.T @ R ≈ I` (`atol=1e-5`) + `det(R) ≈ +1` (`atol=1e-5`), rejecting scaling, shear, singular, and reflection matrices | `isaac_peginhole_env.py::validate_static_scene_descriptor` |
| 6 | Physical parameter `NaN`/`Inf` & wrench validation | Added `_require_finite_float()` before all range checks; validated peg/hole/material/camera/depth/wrench frame & units | `isaac_peginhole_env.py`, `test_static_scene_so3_and_finiteness_validation` |
