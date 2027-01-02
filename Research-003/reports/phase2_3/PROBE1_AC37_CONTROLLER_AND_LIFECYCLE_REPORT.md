# HOROS PROBE-1 — AC.37 Controller and Lifecycle Report (Workstream B)

**Date:** 2027-01-02  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `f49d79549e3e0c8bd53931abd90fd795a11bf034`

## Verified Production Hashes (Unchanged)
| File | SHA-256 | Verified Capabilities |
|---|---|---|
| `franka_contact_touch_diagnostic_ac32s.py` | `118BAA048377605A014EE4261D6786A2691AF7F579DB9A67A6AFFB411AA64029` | `AC.32S` timestep-invariant, `D1` (14 required kwargs, zero defaults), `D2` (`500 Hz` substep force mandatory), `D3` (in-controller downward quaternion guard), contact detection, max-force abort, penetration protection, safe retraction |
| `isaac_live_scene.py` | `E160CF92941955BA29AC62AA2249DD58E100A7385F11085A26BD8CE332A7C7B7` | `track_friction_forces=True`, `[1, 1, 4, 3]` 4-wall normal + friction + resultant (`AC.37P6 Run 02` live-verified to `0.0003%`!) |
| `phase21_episode_collector.py` | `AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C` | `_lifecycle_lock`, `_owner_thread_id`, sticky failure state, `shutdown_on_owner_thread=True`, Strategy B (`call_sim_ctx_stop=False`) |
| `phase23ac37_pre_shutdown_capture.py` | `69A6FB6D8D5E382E7555893B0392EC64744CC97D9F3794C5FDEF0D7F172B57BF` | Atomic pre-shutdown write + `fsync()` + canonical SHA-256 (verified live in AC.37P4 & AC.37P6) |

**Integration gap remaining:** `capture_before_shutdown()` and `franka_contact_touch_diagnostic_ac32s.py` are not yet wired into the single-use live Franka contact runner script.
