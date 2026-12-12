# HOROS PROBE-1 — Phase 0.3A.1 Exit Review

**Status:** `PHASE_0_3A1_COMPLETE_STOPPING_BEFORE_PHASE_0_3B`  
**Branch:** `research/probe1-phase0-3a1-preflight-hardening`  
**Governance:** Zero model training, zero new authorizations, zero checkpoint modifications, zero simulator startup/physics ticks, zero rollouts, zero protected-split accesses, zero ContactWorld execution, and zero paid cloud provisioning occurred.

---

## 1. Exit Criteria Summary

1. **All 5 PR #112 CodeRabbit findings + static scene completeness closed:** Verified (`PROBE1_PHASE0_3A1_REVIEW_CLOSURE_REPORT.md`).
2. **Fail-closed `runtime_preflight.py`:** Blocks on missing/unverified OS/distro, architecture, Python 3.11, glibc >= 2.35, NVIDIA driver >= 580.65.06, VRAM >= 16 GiB, RAM >= 32 GB, disk >= 50 GB, `isaacsim==5.1.0`, `isaaclab==2.3.x`, and pinned commit `37ddf626871758333d6ed89cf64ad702aef127d0`.
3. **Complete static scene validator:** Validates Franka Panda articulation, `peg_rigid_body`, `hole_fixture`, `physics_material`, both RGB-D cameras (resolution, finite intrinsics, SO(3) extrinsics), `wrench_interface`, and `tactile_sensor` (`live_physics_validated: false`).
4. **Live simulator execution:** Remains **BLOCKED** locally; clean-host Ubuntu 22.04 installation has **not** yet been tested.
5. **Test suite:** All existing and new negative tests in `Research-003/tests` pass (`pytest Research-003/tests -v`).
