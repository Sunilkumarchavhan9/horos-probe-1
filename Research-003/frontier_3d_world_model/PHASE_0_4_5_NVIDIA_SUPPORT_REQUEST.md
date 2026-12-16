# HOROS PROBE-1 — NVIDIA Inception Technical Support Request (DRAFT — DO NOT SEND)

**Organization:** HOROS Physical Intelligence Research Group (`HOROS PROBE-1`)  
**Subject:** Isaac Sim 5.1.0 + Isaac Lab 2.3.2 Headless RTX `SIGSEGV` in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` on L40S across Driver `595.112.13` (Native AWS Linux) and `620.70.10` (Modal gVisor)

---

## 1. Research Context
We are developing **HOROS PROBE-1**, an action-conditioned physical world model for contact-rich robotic manipulation (Franka Panda peg-in-hole with dual 320x180 RGB-D cameras and PhysX contact telemetry) using **Isaac Sim `5.1.0.0`** (`Kit 107.3.3`) and **Isaac Lab `v2.3.2`** (`0.54.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`).

## 2. Environments & Observed Identical Crash
We reproduced the exact same native C++ segmentation fault on two independent L40S cloud environments:

1. **Environment A — Native Linux VM (NVIDIA Brev / AWS `g6e.2xlarge`):**
   - **GPU:** NVIDIA L40S (`46068 MiB`, PCI `10de:26b9`, Ada Lovelace)
   - **OS / Kernel:** Ubuntu `22.04.5 LTS` x86_64, native AWS Linux `6.8.0-1073-aws` (`nvidia`, `nvidia_uvm`, `nvidia_modeset`, `nvidia_fs`, `ecc` loaded)
   - **Driver / Vulkan:** `595.112.13`, CUDA `13.2`, `vulkaninfo --summary` verified `Vulkan 1.3.204` (`NVIDIA L40S`)
   - **Dump ID:** `9c1e8be0-5940-4202-2d6de888-b5c6c6f4` (`UptimeSeconds = 11`)

2. **Environment B — Serverless Container (Modal):**
   - **GPU:** NVIDIA L40S (`46068 MB` Vulkan / `45508 MiB` CUDA)
   - **OS / Kernel:** Ubuntu `22.04.5 LTS` x86_64, `4.19.0-gvisor` (`nvproxy`)
   - **Driver:** `620.70.10`
   - **Dump ID:** `915145de-69db-4c7a-570ac1a6-a52ef075` (`UptimeSeconds = 21`)

- **Container Stack (both environments):** Python `3.11.11`, PyTorch `2.7.0+cu128`, `isaacsim[all,extscache]==5.1.0`, `isaaclab==0.54.2`, `libvulkan1`, `vulkan-tools`, `libxt6`, `libegl1`, `libglx-mesa0`, `/etc/vulkan/icd.d/nvidia_icd.json`.
- **Crash Stack Trace (identical across both environments):**
  - `AppLauncher(headless=True, enable_cameras=True)` loads `isaaclab.python.headless.rendering.kit`.
  - `gpu.foundation.plugin` initializes Vulkan (`Graphics API: Vulkan`), `omni.physics.physx.plugin` and `omni.replicator.core` load.
  - `SIGSEGV` (`returncode=-11`) occurs at:
    `omni::usd::UsdContext::newStage()+0x17c` → `omni::usd::UsdManager::createHydraEngine()` → `libomni.hydra.rtx.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.

## 3. Technical Questions for NVIDIA Inception
1. Is the `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` `SIGSEGV` in Isaac Sim `5.1.0` (`Kit 107.3.3`) a known driver-ABI incompatibility with **R595 (`595.112.13`)** and **R620 (`620.70.10`)** drivers, and does downgrading to **R580 (`580.65.06+`)** resolve it?
2. Are specific Docker flags (e.g., `--ipc=host`, `.nv/ComputeCache` mount) or Kit experience settings required for `isaaclab.python.headless.rendering.kit` in headless Ubuntu 22.04 containers on L40S?
3. Can HOROS PROBE-1 access **NVIDIA Cloud Partner (NCP)** L40S instances or **Inception-eligible cloud credits** pre-validated on the R580 driver branch?
