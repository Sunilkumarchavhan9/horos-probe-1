# HOROS PROBE-1 — Phase 2.2 Modal Deployment Report

- **Status:** `DEPLOYMENT_CONFIG_READY` / `OWNER_APPROVAL_REQUIRED`
- **Modal Resource Provisioned:** `false` (`MODAL_RESOURCE_PROVISIONED: false`)
- **Costs Incurred This Phase:** `\$0.00`
- **Workspace Profile:** `sunilkumarchavhan9` (`modal 1.7.1`, `0` running apps, `0` secrets)

## Existing Reusable Volumes (Verified Read-Only)
| Volume | Mount Path | Existing Directories | Reusable |
|---|---|---|---|
| `horos-probe1-kit-cache` | `/vol/kit_cache` | `xdg_cache` | Yes |
| `horos-probe1-sim-outputs` | `/vol/sim_outputs` | `smoke_test_reports`, `datasets` | Yes |

## Storage & Cost Estimate (Before Provisioning)
- **Container image (`Dockerfile.isaaclab23`):** `~22 GB` (Ubuntu 22.04, Python 3.11.11, PyTorch 2.7.0+cu128, Isaac Sim 5.1.0, Isaac Lab v2.3.2, `franka_ros`).
- **Kit shader cache (`horos-probe1-kit-cache`):** `~4 GB` persisted across runs.
- **Single diagnostic episode output (`horos-probe1-sim-outputs`):** `~25 MB`.
- **Target GPU:** Modal `L40S` (`48 GB` VRAM, `32,768 MiB` host RAM, `single_use_containers=True`, `retries=0`, `max_containers=1`).
- **Estimated rate:** `~\$1.95/hr` (`~\$0.49` for one 15-minute startup/scene/shutdown qualification run, excluding one-time cold image build).
- **Cleanup:** `modal_sim_app.py` enforces `min_containers=0`, `single_use_containers=True`, and deadline cancellation (`fc.cancel(terminate_containers=True)`).

## Exact Approval Required
Owner approval is required to:
1. Build/run `Research-003/docker/Dockerfile.isaaclab23` on Modal `L40S` (with explicit NVIDIA EULA acceptance record).
2. Execute the read-only headless startup, scene load, actuator inspection, short physics smoke test, and shutdown.
3. Separately authorize collecting `p16_nominal_approach_00` (`LIVE_EPISODE_NOT_AUTHORIZED`).
