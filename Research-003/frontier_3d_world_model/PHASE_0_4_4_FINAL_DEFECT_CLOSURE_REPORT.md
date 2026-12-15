# HOROS PROBE-1 — Phase 0.4.4 Final Defect Closure Report

**Branch:** `research/probe1-phase0-4-4-final-defect-closure`
**Base `main` Commit:** `5757b46` (PR #131 merged)
**Cloud Activity:** **ZERO** (no Modal jobs, no remote builds, no GPU provisioning, no EULA acceptance).

---

## 1. Closed Defects Summary
1. **B-02 (Lifecycle & USD Stage Cleanup):** `IsaacLabEpisodeBackend._ensure_scene_for_config()` stops the active `SimulationContext`, calls `SimulationContext.clear_instance()`, and invokes `omni.usd.get_context().new_stage()` whenever `scene_hash` changes across episodes, while preserving single-process `AppLauncher` init/shutdown.
2. **B-03 (Alignment Offset Preservation):** `episode_spec_to_scene_spec()` encodes `initial_alignment_offset_m = (dx, dy)` into `PegHandAttachmentSpec.offset_pos_m`, preserving requested alignment relative to `panda_hand` across reset and varying robot starting postures.
3. **B-04 (Actual USD Material & Geometry Queries):** `extract_live_physx_effective_config()` resolves bound physics materials via `UsdShade.MaterialBindingAPI(peg_prim).GetDirectBinding("physics").GetMaterial()` and computes hole wall widths via `ComputeLocalToWorldTransform` + `xformOp:scale` (failing closed if unbound or invalid).
4. **B-08 (Scientifically Valid Dataset Design):** `build_physical_variation_matrix(mode="full", seeds_per_config=3..5)` generates `60` physical configurations x `3..5` seeds (`180..300` episodes) with `action_scale_m_rad` decorrelated across `(0.010, 0.015, 0.020, 0.025)` and verified leakage-free `40/10/10` config splits.

---

## 2. GO / NO-GO Readiness Decisions
- **Operation A — Runtime Qualification (`phase03g_qualification`): `GO`** (pending explicit human approval + NVIDIA EULA acceptance).
- **Operation B — Smoke Collection (`phase043_smoke_collection`): `GO` (after PR merge & Operation A pass)** — B-02, B-03, B-04, B-05, B-06, B-07 software fixes are in place; live USD/PhysX behavior still requires first-run confirmation during Operation B.
- **Operation C — Pilot / Full Collection (`phase043_pilot_collection` / `full`): `GO` only after Operation B passes** (pending separate budget approval).
