# HOROS PROBE-1 — Isaac Lab Simulator Integration Report

**Target Stack:** Isaac Lab `v2.3` / Isaac Sim `5.1`  
**Implementation:** `Research-003/src/probe1_3d/isaac_peginhole_env.py`

---

## 1. Validation Level Distinction

| Component | Validation Level Achieved | Status |
| :--- | :--- | :---: |
| Scene descriptor (`build_isaac_lab_scene_descriptor`) | Implemented interface & structural validation | **PASS** |
| Two RGB-D camera configs (`wrist_rgbd`, `workspace_rgbd`, `320x180`) | Intrinsics/extrinsics matrix contract validated | **PASS** |
| Explicit `64 x 3` tactile interface (`TactilePadInterface`) | Shape & finiteness contract validated (distinct from 6-axis wrench) | **PASS** |
| `DeterministicEpisodeRecorder` (`100 Hz` / `20 Hz` `5:1` clock) | Timestamp alignment & counterfactual initialization tested | **PASS** |
| **Live Isaac Lab v2.3 / Isaac Sim 5.1 instantiation** | **Requires Isaac Sim 5.1 / Isaac Lab 2.3 runtime (absent on local Windows host)** | **BLOCKED** |

## 2. Fail-Closed Runtime Verification

`check_isaac_lab_runtime()` returned `isaac_lab_available: false` (`isaacsim`, `isaaclab`, `omni.isaac.lab` all `ModuleNotFoundError`), and `instantiate_isaac_lab_scene()` raises `RuntimeError` rather than substituting synthetic physics. Zero physics ticks or task trajectories were executed.
