# HOROS PROBE-1 — AC.36 Startup Report (Live Executed)

**Date:** 2027-01-02  
**Diagnostic ID:** `phase23ac35-isaac510-lifecycle-01`  
**Modal App ID:** `ap-StDVCEMnLollcUBYsrCE35`  
**Image ID:** `im-wL9XuJayzChwRHFFcTmd43` *(resolved with ZERO rebuild)*  
**Manifest SHA-256:** `DC49BF83635F075DCAFD56144C4FA1316370DB81160389600B6A127C43718D51`  
**Scope:** `LIFECYCLE_ONLY` (`0` contact steps, `0` training, `0` persistence, `0` checkpoints, `retries=0`)

## Live Startup Verification
- **GPU:** `NVIDIA L40S`, Driver `620.70.10`, Graphics API `Vulkan`, `46068 MB` VRAM (`OS: Ubuntu 22.04.5 LTS`, Kernel `4.19.0-gvisor`).
- **Isaac Sim:** `5.1.0` (`kit_20270102_073441.log`).
- **Startup timeline:**
  - `07:34:41 UTC` — Kit launched
  - `07:34:43–07:34:44 UTC` — plugins & Vulkan initialized
  - `07:34:52 UTC` (`10.245 s`) — `SimulationContext` initialized (`isaaclab_2027-01-02_07-34-52.log`)
- **Result:** **STARTUP SUCCESS** (`AppLauncher` + `SimulationContext` created cleanly on `cuda:0`).
