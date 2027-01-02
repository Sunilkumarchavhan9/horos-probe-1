# HOROS PROBE-1 — Unified Contract Implementation Report (`probe1_unified_embodied_v1.0`)

**Date:** 2027-01-02  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `e2688c3bbad1a80f334954d590146d1c23e1311d` *(fast-forwarded from `ba471f89`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`  
**Cloud Spend / Live Runs:** `$0.00`, zero Modal/GPU/Isaac Sim/Franka runs, zero commits/pushes.

## Files Created (All Existing Files Left Untouched)
| File | SHA-256 |
|---|---|
| `Research-003/src/probe1_world_model/unified_embodied_contract.py` | `0C3DC261EB0BD0EDB3FAB1E346C85C67B48CD3AF9506533F403FBA5FD51FAD3D` |
| `Research-003/tests/test_phase1_unified_embodied_contract.py` | `508001348300928FFB1C7F7FE6D19817E2E095B538C826486F5F3B718EF24239` |

## Compatibility & Architecture Decisions
- Implemented as a **separate versioned module** (`probe1_unified_embodied_v1.0`) so `franka_task_contract.py`, `isaac_live_scene.py`, `contact_sensor_ac37p3.py`, and all existing consumers remain **100% backward compatible**.
- `UnifiedModalityMasks` enforces: `contact_resultant_force_w` mask cannot be `True` unless both normal and friction masks are `True`; `wrench_6d` mask is **always `False`**.
- `batch_observable_steps()` preserves missing entries as **`NaN`** (never `0.0`) with `mask = False`.
- `UnifiedPrivilegedSidecar` is structurally excluded from `to_observable_dict()`, `observable_sha256()`, and `serialize_unified_observable_json()`.
