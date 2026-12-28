# HOROS PROBE-1 — Phase 2.3D Headless Physics Runtime Stabilization

- **Branch:** `research/probe1-p23-live-isaac-qualification`
- **Base Commit:** `1a61e2f1193c9144fb7ada636ebf256481f13252`
- **Scope:** Local stabilization + regression tests + dry-run only (**zero Modal provisioning, zero spend**).

## Root Cause of Phase 2.3C SIGSEGV (`returncode: -11`)
In Phase 2.3C (`ap-cgomC6N9YHIYAoNrJP01o3` / `fc-01MAXGMCW508V7SPMXJ686KYFQ`), `SimulationApp` reached `[18.989s] app ready` on `NVIDIA L40S` (`46,068 MB` VRAM, driver `620.70.10`, Ubuntu `22.04.5`, kernel `4.19.0-gvisor`), then logged:
`[Warning] [rtx.neuraylib.plugin] [GPU:RENDER] 0.1 GPU rend warn : It appears that the "nvidia" kernel module is not loaded.`
and crashed with **SIGSEGV (`-11`)** inside `librtx.scenedb.plugin.so` / `libcarb.scenerenderer-rtx.plugin.so` / `libomni.hydra.rtx.plugin.so`.

## Comparison: Failed Phase 2.3C vs. Working `phase03g`/`phase043` vs. Stabilized Phase 2.3D

| Setting | Failed Phase 2.3C | Working `phase03g` / `phase043` | Stabilized Phase 2.3D |
|---|---|---|---|
| Launcher | `SimulationApp({"headless": True})` | `AppLauncher(headless=True, enable_cameras=False, experience=".../isaaclab.python.headless.kit")` | `AppLauncher(headless=True, enable_cameras=False, experience=".../isaaclab.python.headless.kit")` |
| Kit experience | `isaacsim.exp.base.python.kit` (loads RTX Hydra) | `isaaclab.python.headless.kit` | `isaaclab.python.headless.kit` |
| Camera env flags | Not set by backend | `ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0` | `ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0` |
| `sim_ctx.step()` | `sim_ctx.step()` (defaults `render=True`) | `sim.step(render=False)` | `_step_sim_context(sim_ctx, render=False)` |
| Scene cameras | `LivePegInHoleSceneSpec(enable_cameras=False)` | `enable_cameras=False` | `enable_cameras=False` |

## Why `headless=True` Alone Was Insufficient
`SimulationApp({"headless": True})` hides the OS window (`--no-window --/app/window/hideUi=1`) but still loads the full `isaacsim.exp.base.python.kit` RTX Hydra renderer stack. Under Modal's `4.19.0-gvisor` kernel, RTX ray-tracing / scene DB plugin initialization segfaults right after `app ready`. Switching to `AppLauncher` with `isaaclab.python.headless.kit`, `enable_cameras=False`, and `sim_ctx.step(render=False)` matches the proven working `phase03g`/`phase043` configuration.

## Remaining Runtime Risks
- Exact live confirmation under Modal `4.19.0-gvisor` is **not yet executed** (mocked tests verify launcher config and `render=False` dispatch only; they are **not** live simulator qualification).
- A future gVisor `simulation_app.close()` hang risk exists (already mitigated in `phase03g` via bounded shutdown if needed in a follow-up live run).
