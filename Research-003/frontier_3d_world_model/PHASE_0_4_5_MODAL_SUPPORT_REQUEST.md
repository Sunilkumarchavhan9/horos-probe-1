# HOROS PROBE-1 — Modal Technical Support Request (DRAFT — DO NOT SEND)

**Subject:** Isaac Sim 5.1.0 Headless RTX Crash in `librtx.scenedb.plugin.so` on Modal L40S (`4.19.0-gvisor`, Driver `620.70.10`)

---

## 1. Summary & App Reference
- **App Name:** `horos-probe1-sim-infra` (App ID: `ap-u3KAytPzuUeNuhxCCT4rkR`)
- **GPU / Image:** NVIDIA L40S, Ubuntu 22.04.5 LTS (`4.19.0-gvisor`), driver `620.70.10`, `NVIDIA_DRIVER_CAPABILITIES=all`, `libvulkan1`, `vulkan-tools`, `libxt6`, `libegl1`, `libglx-mesa0`, `/etc/vulkan/icd.d/nvidia_icd.json`
- **Workload:** Isaac Sim `5.1.0.0` + Isaac Lab `v2.3.2` (`isaaclab.python.headless.rendering.kit`)

## 2. Observed Behavior & Cross-Provider Comparison
1. On Modal L40S (`4.19.0-gvisor`, driver `620.70.10`), `nvidia-smi`, `torch.cuda.is_available()`, `gpu.foundation.plugin` Vulkan initialization (`Graphics API: Vulkan | GPU 0: NVIDIA L40S | 46068 MB`), `omni.physics.physx.plugin`, and `omni.replicator.core` all initialized successfully.
2. At 21s uptime, `rtx.neuraylib.plugin` logged `It appears that the "nvidia" kernel module is not loaded.`, followed by a native Breakpad crash in `omni::usd::UsdManager::createHydraEngine` → `libomni.hydra.rtx.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.
3. **Cross-provider note:** We subsequently reproduced the exact same `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` `SIGSEGV` on a native AWS Linux (`6.8.0-1073-aws`) L40S VM running driver `595.112.13` (without gVisor), strongly pointing to Isaac Sim `5.1.0` requiring the **R580 (`580.65.06+`)** driver branch rather than `595.x`/`620.x`.

## 3. Technical Questions for Modal
1. Can a Modal workspace pin an **R580 driver branch (`580.65.06+`)** on L40S workers for Isaac Sim `5.1.0` compatibility?
2. Does Modal's `4.19.0-gvisor` `nvproxy` support `rtx.neuraylib.plugin` / `librtx.scenedb.plugin.so` once the host driver matches R580, or does `"nvidia" kernel module is not loaded` indicate an `nvproxy` limitation?
3. Is there a non-gVisor VM/container execution option on Modal for Omniverse/Isaac Sim RTX rendering?
