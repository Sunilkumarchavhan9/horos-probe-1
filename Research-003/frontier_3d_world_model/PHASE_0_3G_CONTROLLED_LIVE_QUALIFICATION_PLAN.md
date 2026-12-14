# HOROS PROBE-1 — Phase 0.3G Controlled Live Runtime Qualification Plan

**Base `main` Commit:** `ffdf0cda2ed2e19873fbea7bfb667e42c7034c15` (PR #124 merged)
**Status:** `PENDING_EXPLICIT_HUMAN_AUTHORIZATION`
**Research Purpose:** Establish a verified physical robotics runtime on Modal `L40S` as the foundation for HOROS's action-conditioned world model (not an infrastructure-only exercise).

---

## 1. Controlled Execution Parameters (Configurable)

- **GPU & Host:** Modal `L40S` (`48 GiB` VRAM), `32768 MiB` (`32 GiB`) container RAM (`ModalSimInfraConfig`).
- **Configurable Duration Limit:** `--max-duration-seconds` (default `900` s = `15` min for initial smoke qualification; hard ceiling `3600` s).
- **Configurable Spend Limit:** `--max-spend-usd` (enforced fail-closed against `estimated_max_cost_usd = (max_duration_seconds / 3600) * estimated_hourly_rate_usd`; at `~$2.30/hr` combined L40S+RAM+CPU rate, a `900 s` cap is `~$0.575` USD max, with actual `5–10 min` execution costing `~$0.19–$0.38` USD, excluding one-time cold image build).
- **Container & Version Pins:** `Dockerfile.isaaclab23` (Ubuntu `22.04`, Python `3.11.11` SHA-256 verified, `torch==2.7.0`, `isaacsim[all,extscache]==5.1.0`, Isaac Lab `v2.3.2` `37ddf626871758333d6ed89cf64ad702aef127d0`, `franka_ros` `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`).
- **Storage & Cleanup:**
  - `horos-probe1-sim-outputs` -> `/vol/sim_outputs` (reports isolated under `/vol/sim_outputs/smoke_test_reports`, separate from `/vol/sim_outputs/datasets`).
  - `horos-probe1-kit-cache` -> `/vol/kit_cache` (`XDG_CACHE_HOME`, `OMNI_CACHE_DIR`) to retain shader caches.
  - `finally: simulation_app.close()` + `sim_outputs_volume.commit()` + `kit_cache_volume.commit()`.
  - `subprocess.run(..., timeout=max_duration_seconds)` enforces hard wall-clock termination.

## 2. Dry-Run vs. Live Execution Separation

- **Dry-Run (Default):** `python Research-003/scripts/modal_sim_app.py --job-id phase03g-dry --job-kind phase03f_qualification --max-duration-seconds 900 --max-spend-usd 1.00` (`DRY_RUN_ONLY`, zero spend, zero GPU).
- **Live Execution:** Requires `--execute` AND all 5 explicit human approval flags (`--accept-nvidia-eula`, `--approve-remote-image-build`, `--approve-gpu-provisioning`, `--approve-paid-job-execution`, `--approve-remote-artifact-write`, `--approver "<NAME>"`).

## 3. Eleven Required Runtime Evidence Checks (`phase03g_qualification.py`)

1. Modal GPU allocation & `L40S` identity
2. NVIDIA driver (`>= 580.65.06`) & CUDA availability
3. `vulkaninfo --summary` device enumeration
4. Headless RTX rendering capability
5. Isaac Sim `5.1.0` startup
6. Isaac Lab `v2.3.2` compatibility
7. Franka Panda scene initialization & measurable joint motion
8. Physics simulation stepping (`50` steps, `dt=0.002`)
9. Measurable gravity drop (`>= 1e-3` m) & finite contact force readings
10. `wrist_rgbd` & `workspace_rgbd` `320x180` finite RGB + positive depth
11. Persisted output artifact & SHA-256 verification

**Explicitly Deferred / Unclaimed:** Physical peg grasping, peg-to-hole insertion trajectories, `wrench_6d` (`NOT_IMPLEMENTED`), and `tactile_sensor` (`NOT_IMPLEMENTED`).
