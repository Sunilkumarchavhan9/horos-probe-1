# HOROS PROBE-1 — AC.36R2 Isaac Sim Compatibility

**Date:** 2027-01-02  
**Source Definition:** `Research-003/docker/Dockerfile.isaaclab23`

- **Base OS:** `ubuntu:22.04`
- **Python (container):** `3.11` (`/opt/isaac_venv`)
- **Isaac Sim:** `isaacsim[all,extscache]==5.1.0`
- **Isaac Lab:** Commit `37ddf626871758333d6ed89cf64ad702aef127d0` (v2.3.2)
- **Live runtime confirmation:** Prior AC.27 & AC.31 runs verified Isaac Sim 5.1.0 on `1 × NVIDIA L40S` (`CUDA=true`, `Vulkan ICD=true`). Live check of current image contents requires launching the container under owner authorization.
