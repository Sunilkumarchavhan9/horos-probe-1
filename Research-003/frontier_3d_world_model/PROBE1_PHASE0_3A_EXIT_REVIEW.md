# HOROS PROBE-1 — Phase 0.3A Exit Review

**Status:** `PHASE_0_3A_COMPLETE_RUNTIME_PROVISIONING_REQUIRED`  
**Branch:** `research/probe1-phase0-3a-runtime-qualification`  
**Governance:** Zero model training, zero authorizations, zero checkpoint modifications, zero simulator rollouts, zero protected-split accesses, zero ContactWorld execution, and zero paid cloud provisioning occurred.

---

## 1. Exit Criteria Checklist

| # | Exit Criterion | Status | Evidence |
|---:|:---|:---:|:---|
| 1 | Suitable GPU deployment target identified & justified | **PASS** | `PROBE1_PHASE0_3A_GPU_DEPLOYMENT_ANALYSIS.md` (`RTX 4090 24 GB` / `L40S 48 GB` Ubuntu 22.04) |
| 2 | Isaac Sim / Isaac Lab installation procedures reproducible | **PASS** | `PROBE1_PHASE0_3A_ISAAC_INSTALLATION_RUNBOOK.md` (`isaacsim==5.1.0`, `IsaacLab v2.3.2`) |
| 3 | Dependency versions pinned | **PASS** | `PROBE1_PHASE0_3A_DEPENDENCY_LOCK.json` |
| 4 | Franka Panda asset import compatibility verified or blocked | **PASS (Blocked on mesh URI)** | `PROBE1_PHASE0_3A_FRANKA_ASSET_INTEGRATION.md` (`franka_ros @ ddd2fffd`, Apache-2.0; `package://` needs Linux USD/mesh resolution) |
| 5 | Scene construction implemented or formally blocked | **PASS (Static) / BLOCKED (Live)** | `PROBE1_PHASE0_3A_SCENE_VALIDATION_REPORT.md` + `validate_static_scene_descriptor` |
| 6 | Camera & sensor integration tests have defined protocol | **PASS** | `PROBE1_PHASE0_3A_SMOKE_TEST_PROTOCOL.md` (Checks A–K) |
| 7 | Compute requirements & costs documented | **PASS** | `PROBE1_PHASE0_3A_GPU_DEPLOYMENT_ANALYSIS.md` |
| 8 | Governance restrictions intact | **PASS** | Local Windows/Python 3.12 untouched; no training/rollouts/provisioning |
| 9 | Full reproducibility manifest exists | **PASS** | `PROBE1_PHASE0_3A_REPRODUCIBILITY_MANIFEST.json` |
| 10 | Independent exit review produced | **PASS** | `PROBE1_PHASE0_3A_EXIT_REVIEW.md` |

## 2. Next Gate

Stopping after opening the PR into `main`. Phase 0.3B (executing `PROBE1_PHASE0_3A_SMOKE_TEST_PROTOCOL.md` on an approved Ubuntu 22.04 `>=24 GB` GPU host) requires explicit human approval.
