# HOROS PROBE-1 — AC.37P6 Live Four-Wall Execution Results Report

**Date:** 2027-01-02  
**Run ID:** `phase23ac37p6-four-wall-sensor-01`  
**Modal App ID:** `ap-ITGtDmMgqz0rbU3ZIIDBFH` (`horos-probe1-ac37p6-four-wall-01`)  
**Image:** `im-wL9XuJayzChwRHFFcTmd43` (`Isaac Sim 5.1.0.0`, `Isaac Lab v2.3.2` / `0.54.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`, `NVIDIA L40S` `46068 MiB`, Driver `620.70.10`)  
**Outcome:** **FIXTURE SETUP ERROR — NOT RETRIED** *(single-use authorization expired)*

## Exact Failure Observed
```
RuntimeError: Unable to find source prim path: '/World/envs/env_.*/HoleFixture'. Please create the prim before spawning.
```
The standalone scratch fixture spawned the four walls under `{ENV_REGEX_NS}/HoleFixture/wall_*` without calling `UsdGeom.Xform.Define(stage, "/World/envs/env_0/HoleFixture")` first (which production `isaac_live_scene.py` does via `ensure_hole_fixture_parent_prim()`).

## Verified Telemetry, Cleanup & Spend
- **Wall duration:** `11.427 s` (`10.952 s` before close; `sim_app.close()` exited in `< 0.5 s` with **no** timeout)
- **Subprocess return code:** `0` *(note: inner script caught the `RuntimeError` cleanly and saved error JSON before close; `cases = {}`)*
- **Pre-shutdown artifact integrity:** `artifact_exists = true`, `1,952 B`, **`artifact_sha256_verified = true`**, `payload_sha256 = 8b63b5abe8c67c039713d4b504b0f7fb3968fd17c1d6373659da31d24aa17b4f`
- **Est. compute cost:** **`~$0.0073 USD`** (`11.427 s` at `$2.30/hr`; well under `$1.00` spend guard; invoice authoritative)
- **Scope preserved:** `franka_loaded=false`, `peg_insertion_executed=false`, `training_occurred=false`, `persistence_occurred=false`, `checkpoint_created=false`, `retries=0`.
- **Single-use authorization:** **EXPIRED**. **AC.38 NOT started.**

## Exact Fix for Next Authorized Run
Define `/World/envs/env_0/HoleFixture` via `UsdGeom.Xform.Define` (or call `ensure_hole_fixture_parent_prim()`) before instantiating `InteractiveScene(FourWallFixtureCfg(...))` — a 2-line fix. Awaiting separate owner authorization to re-run.
