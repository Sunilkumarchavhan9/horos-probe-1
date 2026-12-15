# HOROS PROBE-1 — NVIDIA Inception Technical Support Request (DRAFT — DO NOT SEND)

**Organization:** HOROS Physical Intelligence Research Group (`HOROS PROBE-1`)  
**Subject:** Isaac Sim 5.1.0 + Isaac Lab 2.3.2 Headless RTX Crash in `librtx.scenedb.plugin.so` on L40S (`620.70.10` / gVisor `4.19.0-gvisor`)

---

## 1. Research Context
We are developing **HOROS PROBE-1**, an action-conditioned physical world model and predictive safety framework for contact-rich robotic manipulation (Franka Panda peg-in-hole with dual 320x180 RGB-D cameras and PhysX contact telemetry) using **Isaac Sim 5.1.0** and **Isaac Lab v2.3.2**.

## 2. Environment & Observed Failure
- **GPU:** NVIDIA L40S (`46068 MB` Vulkan / `45508 MiB` CUDA, PCI `10de:26b9`)
- **OS / Kernel:** Ubuntu 22.04.5 LTS x86_64, `4.19.0-gvisor` (Modal serverless GPU container using `nvproxy`)
- **Reported Driver:** `620.70.10` (`NVIDIA_DRIVER_CAPABILITIES=all`, `/etc/vulkan/icd.d/nvidia_icd.json`, `libxt6`, `libegl1`, `libglx-mesa0`)
- **Versions:** Python `3.11.11`, PyTorch `2.7.0+cu128`, `isaacsim==5.1.0.0`, `isaaclab==0.54.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`)
- **What Succeeded:** `nvidia-smi`, `torch.cuda`, `gpu.foundation.plugin` Vulkan initialization (`Graphics API: Vulkan`), `omni.physics.physx.plugin`, and `omni.replicator.core` all initialized.
- **Fatal Crash (Uptime 21s):**
  - Warning immediately prior: `[rtx.neuraylib.plugin] [GPU:RENDER] 0.1 GPU rend warn : It appears that the "nvidia" kernel module is not loaded.`
  - Breakpad crash inside `omni::usd::UsdManager::createHydraEngine` → `libomni.hydra.rtx.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.

## 3. Technical Questions for NVIDIA Inception
1. Is **Isaac Sim 5.1.0** headless RTX rendering (`omni.hydra.rtx` / `librtx.scenedb.plugin.so`) supported on driver **`620.70.10`**, or is an R580 production branch driver (`580.65.06+`) strictly required?
2. Does `librtx.scenedb.plugin.so` / `rtx.neuraylib.plugin` require a native Linux `nvidia` kernel module (incompatible with gVisor `nvproxy`), or are there specific Kit flags/settings for sandboxed GPU proxies?
3. What is the NVIDIA-recommended native Linux VM / container deployment configuration for headless Isaac Sim 5.1.0 dual-RGB-D simulation on L40S?
4. Can HOROS PROBE-1 access **NVIDIA Cloud Partner (NCP)** L40S instances or **Inception-eligible cloud credits** with validated R580 drivers?
