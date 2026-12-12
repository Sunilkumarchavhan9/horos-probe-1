# HOROS PROBE-1 — Phase 0.3A.1 Review Closure Report

**Target PR:** `horos-probe-1#112` (5 CodeRabbit findings + static scene completeness)

| # | Review Finding | Resolution | Evidence |
|---:|:---|:---|:---|
| 1 | `PROBE1_PHASE0_3A_GPU_DEPLOYMENT_ANALYSIS.md:15` — Mark A100 unsuitable (no RT cores) | Marked A100 and H100 **No — Unsuitable**; kept RTX 4090 & L40S; labeled prices as estimates | `PROBE1_PHASE0_3A_GPU_DEPLOYMENT_ANALYSIS.md` |
| 2 | `PROBE1_PHASE0_3A_ISAAC_INSTALLATION_RUNBOOK.md:28` — Install extension packages via `./isaaclab.sh --install`, not `pip install -e .` | Replaced with `isaacsim[all,extscache]==5.1.0`, `torch==2.7.0+cu128`, and `./isaaclab.sh --install`; noted clean install not yet tested | `PROBE1_PHASE0_3A_ISAAC_INSTALLATION_RUNBOOK.md` |
| 3 | `isaac_peginhole_env.py:258` — Validate physics material physical ranges before returning static success | Added strict range checks (`0 <= dynamic <= static <= 5`, `0 <= restitution <= 1`, `contact_offset > 0`, `rest_offset >= 0`) | `isaac_peginhole_env.py::validate_static_scene_descriptor` |
| 4 | `runtime_preflight.py:74` — Check distro, glibc, NVIDIA driver, and system RAM (`>= 32 GB`) | Added `distro_id`, `distro_version`, `glibc_version`, `nvidia_driver_version`, `system_ram_gb`, `isaaclab_git_commit`; missing/unverified values fail closed | `runtime_preflight.py::evaluate_runtime_compatibility` |
| 5 | `runtime_preflight.py:97` — Compare installed Isaac Sim/Lab versions against exact pins | Enforced `isaacsim_version == "5.1.0"`, `isaaclab_version.startswith("2.3.")` (rejecting `"installed"`/`"unknown"`/`"2.2.0"`), and pinned commit | `runtime_preflight.py::evaluate_runtime_compatibility` |
| 6 | Additional completeness: explicit `peg_rigid_body`, `wrench_interface`, and finite SO(3) camera checks | Added `peg_rigid_body` & `wrench_interface` to `build_isaac_lab_scene_descriptor()` and full matrix/finiteness validation | `isaac_peginhole_env.py` + `test_phase03a_runtime_preflight.py` |
