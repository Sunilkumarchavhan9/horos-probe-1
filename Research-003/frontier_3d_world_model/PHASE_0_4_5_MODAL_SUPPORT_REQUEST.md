# HOROS PROBE-1 — Modal Technical Support Request (DRAFT — DO NOT SEND)

**Subject:** Isaac Sim 5.1.0 Headless RTX Crash in `librtx.scenedb.plugin.so` on Modal L40S (`4.19.0-gvisor`, Driver `620.70.10`)

---

## 1. Summary & App Reference
- **App Name:** `horos-probe1-sim-infra` (App ID: `ap-u3KAytPzuUeNuhxCCT4rkR`)
- **GPU / Image:** NVIDIA L40S, Ubuntu 22.04.5 LTS (`4.19.0-gvisor`), driver `620.70.10`, `NVIDIA_DRIVER_CAPABILITIES=all`, `libvulkan1`, `vulkan-tools`, `libxt6`, `libegl1`, `libglx-mesa0`, `/etc/vulkan/icd.d/nvidia_icd.json`
- **Workload:** Isaac Sim `5.1.0.0` + Isaac Lab `v2.3.2` (`--/rtx/verifyDriverVersion/enabled=false`, `isaaclab.python.headless.rendering.kit`)

## 2. Observed Behavior
1. `nvidia-smi`, `torch.cuda.is_available()`, `gpu.foundation.plugin` Vulkan initialization (`Graphics API: Vulkan | GPU 0: NVIDIA L40S | 46068 MB`), `omni.physics.physx.plugin`, and `omni.replicator.core` all initialized successfully.
2. At 21s uptime, `rtx.neuraylib.plugin` logged `It appears that the "nvidia" kernel module is not loaded.`, followed immediately by a native Breakpad crash in `omni::usd::UsdManager::createHydraEngine` → `libomni.hydra.rtx.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.

## 3. Technical Questions for Modal
1. Does Modal's `4.19.0-gvisor` `nvproxy` on driver **`620.70.10`** support Omniverse Kit's `omni.hydra.rtx` / `librtx.scenedb.plugin.so` / `rtx.neuraylib.plugin`?
2. Is the `"nvidia" kernel module is not loaded` warning + `librtx.scenedb.plugin.so` crash caused by an unsupported `nvproxy` ioctl, missing `/proc/driver/nvidia` / kernel-module emulation, or driver `620.70.10` incompatibility with Isaac Sim 5.1.0?
3. Can a Modal workspace pin an R580 driver branch (`580.65.06+`) or run a non-gVisor VM/container option for Omniverse/Isaac Sim RTX rendering?
