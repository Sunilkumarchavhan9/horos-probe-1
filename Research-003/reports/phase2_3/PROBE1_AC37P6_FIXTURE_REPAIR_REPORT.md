# HOROS PROBE-1 — AC.37P6 Fixture Repair Report

**Date:** 2027-01-02  
**Status:** **`READY_FOR_FRESH_FOUR_WALL_AUTHORIZATION`** *(NOT launched)*  
**Repaired Fixture SHA-256:** `354A14C157F8B0E406234D508BDDA5BA697F70B1A8160CF6BBB3AE01D452B571` (`ac37p6_four_wall_sensor_run.py`)  
**Production Code Modified:** **NONE** (`isaac_live_scene.py` unchanged at `E160CF92941955BA29AC62AA2249DD58E100A7385F11085A26BD8CE332A7C7B7`)

## Root Cause & Minimal Fix
Run `phase23ac37p6-four-wall-sensor-01` failed before spawning walls because `/World/envs/env_0/HoleFixture` was not yet defined.  
The standalone fixture now explicitly:
1. Checks `stage = omni.usd.get_context().get_stage()` is non-`None`.
2. Calls `UsdGeom.Xform.Define(stage, p)` for `("/World", "/World/envs", "/World/envs/env_0", "/World/envs/env_0/HoleFixture")`.
3. Verifies `stage.GetPrimAtPath("/World/envs/env_0/HoleFixture").IsValid()` **before** `InteractiveScene(...)`.
4. Verifies all 4 wall prims (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) resolve as valid USD prims after spawning.
5. Uses run ID `phase23ac37p6-four-wall-sensor-02` and ephemeral artifact path `/tmp/horos_ac37p6_four_wall_02.json`.
