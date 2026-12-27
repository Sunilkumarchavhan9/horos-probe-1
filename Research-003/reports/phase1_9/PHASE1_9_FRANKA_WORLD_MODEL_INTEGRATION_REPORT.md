# HOROS PROBE-1 — Phase 1.9 Franka World Model Integration Report

**Branch:** `research/probe1-p19-franka-world-model-integration` (from `7e39ef546c08b49eae19fb7200215af6b173b235`)  
**Status Summary:** Native Franka 14-D/7-D `FrankaHCTTWorldModel` **implemented, tested, and CUDA-qualified** on `NVIDIA GeForce RTX 5070 Laptop GPU` (`compute_capability: 12.0`, `torch==2.7.0+cu128`). **No model training occurred** (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`).

---

## 1. Component Status Matrix

| Capability | Status | Evidence |
| --- | --- | --- |
| Native Franka 14-D/7-D HCTT model (`franka_hctt_world_model.py`) | **Implemented & CUDA Qualified** | Reuses `RotaryPositionEmbedding`, `HCTTDecoderLayer`, `build_causal_history_future_mask` directly from `Research-002/src/world_model_vnext/hctt.py` |
| Multi-horizon outputs `(1, 3, 5, 10, 20)` | **Implemented & Tested** | `horizon_predictions` verified for all 5 horizons |
| Action conditioning & causal no-future-leakage | **Tested** | `test_action_conditioning_and_causal_no_future_leakage` PASSED |
| Optional wrench mask isolation | **Tested** | Masked `NaN` vs `999.0` yields identical predictions (`atol=1e-7`) |
| Checkpoint save/reload round-trip (GPU) | **CUDA Qualified** | `max_abs_diff = 0.0` in `eval()` mode |
| RTX 5070 batch sweep (`1..32`) | **CUDA Qualified** | Largest qualified batch size: **`32`** (`197.97 MiB` alloc / `224.0 MiB` reserved, `12.95 ms` fwd / `14.38 ms` bwd / `1.70 ms` step) |
| Calibrated uncertainty / contact-mode / failure heads | **Not Implemented** | Requires labeled real Franka dataset & authorized training |
| Real Isaac Sim 100-episode pilot | **Blocked / Requires Owner Authorization** | See `PHASE1_9_SIMULATOR_READINESS_REPORT.md` |

---

## 2. RTX 5070 Laptop GPU Batch-Size Sweep (`rtx5070_batch_sweep.json`, SYNTHETIC)

| Batch Size | Fwd (ms) | Bwd (ms) | Step (ms) | Peak Alloc (MiB) | Peak Reserved (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` *(cold warmup)* | `1275.14` | `906.67` | `154.41` | `112.82` | `118.0` |
| `2` | `9.77` | `28.29` | `1.74` | `112.85` | `120.0` |
| `4` | `8.91` | `10.46` | `1.82` | `112.94` | `124.0` |
| `8` | `11.34` | `16.84` | `1.87` | `113.13` | `124.0` |
| `16` | `9.32` | `35.15` | `1.89` | `136.60` | `164.0` |
| **`32`** | **`12.95`** | **`14.38`** | **`1.70`** | **`197.97`** | **`224.0`** |
